from __future__ import annotations

import asyncio
import copy
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

import httpx
import pytest

from agent.autonomous.launch_admission import answer_tool_question
from agent_gateway import AgentRunner, AgentSessionLog, TaskRegistry, TaskState
from agent_gateway.task_registry import RegistryOwner
from agent_gateway.approval_policy import RunContext
from agent_gateway.event_log import EventLog
from agent_gateway.registry_scope import NoRegistryScope
from agent_gateway.runner_background_lifecycle import (
  ensure_session_background_runtime,
  get_session_background_runtime,
)
from agent_gateway.server_chat_helpers import (
  _catch_up_turn_transcript_async,
  _write_turn_transcript_entries_async,
)
from agent_gateway.session import SessionStream
from agent_gateway.skills import SkillLoader
from agent_gateway.sub_agent import make_run_agent_handler
from agent_gateway.tool_dispatcher import ToolDispatcher
from api.product_tool_registration import product_tool_registration_composition
from gateway_test_support.host_policy import owner_session_host_policy  # noqa: F401
from gateway_test_support.streaming_transport import _patch_asgi_transport_streaming  # noqa: F401
from hank_model_transport.policy_imports import configure_server_policy
from hank_model_transport.providers import ModelInfo, StreamEvent
from test_sub_agent_resume import _NullMcpClient, _ResumeTestProvider, _write_skill


@pytest.mark.asyncio
async def test_off_loop_transcript_catch_up_12k_events_keeps_event_loop_responsive_and_exact_once(
  tmp_path: Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """w-f686ad: 12k+ unwritten deltas flush off-loop in one batched open without stalling asyncio."""
  session_id = "sess_catchup_12k"
  event_log = EventLog(session_id=session_id, defer_terminal_close=True)
  total_events = 12_000
  entries = []
  for idx in range(1, total_events):
    entry = event_log.append({
      "type": "thinking_delta" if idx % 5 != 0 else "text_delta",
      "text": f"chunk-{idx:05d}-" + ("x" * 64),
    })
    assert entry is not None
    entries.append(entry)
  terminal = event_log.append({
    "type": "stream_complete",
    "terminal_disposition": "completed",
  })
  assert terminal is not None
  entries.append(terminal)

  active_turn = SessionStream(event_log=event_log, runner_task=None)

  # Pre-write the first 250 entries via the live subscriber batch helper.
  ok_initial = await _write_turn_transcript_entries_async(
    active_turn,
    [(int(e.seq), dict(e.event)) for e in entries[:250]],
    transcript_dir=tmp_path,
    session_id=session_id,
    user_id="alice",
    channel="excel",
  )
  assert ok_initial is True
  assert len(active_turn.transcript_written_seqs) == 250

  transcript_path = tmp_path / f"{session_id}.jsonl"
  jsonl_opens = 0
  real_open = open

  def _counting_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
    nonlocal jsonl_opens
    if Path(file) == transcript_path and "a" in mode:
      jsonl_opens += 1
    return real_open(file, mode, *args, **kwargs)

  monkeypatch.setattr("builtins.open", _counting_open)

  stalls_ms: list[float] = []
  stop_sampling = asyncio.Event()

  async def _sample_loop_latency() -> None:
    interval = 0.002
    while not stop_sampling.is_set():
      t0 = time.perf_counter()
      await asyncio.sleep(interval)
      overshoot_ms = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
      stalls_ms.append(overshoot_ms)

  sampler = asyncio.create_task(_sample_loop_latency())
  try:
    # Run concurrent subscriber overlap + full turn-end catch-up simultaneously.
    subscriber_overlap = asyncio.create_task(
      _write_turn_transcript_entries_async(
        active_turn,
        [(int(e.seq), dict(e.event)) for e in entries[200:600]],
        transcript_dir=tmp_path,
        session_id=session_id,
        user_id="alice",
        channel="excel",
      )
    )
    catchup_task = asyncio.create_task(
      _catch_up_turn_transcript_async(
        active_turn,
        event_log,
        transcript_dir=tmp_path,
        session_id=session_id,
        user_id="alice",
        channel="excel",
      )
    )
    overlap_ok, catchup_ok = await asyncio.gather(subscriber_overlap, catchup_task)
  finally:
    stop_sampling.set()
    await sampler

  assert overlap_ok is True
  assert catchup_ok is True
  # At most 2 append opens total (one for subscriber_overlap batch, one for catch-up batch), never O(N).
  assert 1 <= jsonl_opens <= 2, f"expected batched O(1) file opens, got {jsonl_opens}"
  assert stalls_ms, "sampler must observe event loop ticks during off-loop write"
  max_stall_ms = max(stalls_ms)
  assert max_stall_ms < 20.0, f"event loop stalled for {max_stall_ms:.2f}ms (budget < 20ms)"

  lines = transcript_path.read_text(encoding="utf-8").splitlines()
  assert len(lines) == total_events
  parsed = [json.loads(line) for line in lines]
  texts = [row.get("text") for row in parsed[:-1]]
  expected_texts = [f"chunk-{idx:05d}-" + ("x" * 64) for idx in range(1, total_events)]
  assert texts == expected_texts
  assert parsed[-1]["type"] == "stream_complete"
  assert len(active_turn.transcript_written_seqs) == total_events


class _HI12StopPolicyProvider(_ResumeTestProvider):
  """Drives root turns and background child turns without mocks on Runner/TaskRegistry."""

  name = "anthropic"

  def __init__(self) -> None:
    self.root_turn_calls = 0
    self.root_block = asyncio.Event()
    self.root_blocking_started = asyncio.Event()
    self.child_ready: dict[str, asyncio.Event] = {}
    self.child_release: dict[str, asyncio.Event] = {}
    self.child_cancelled: dict[str, asyncio.Event] = {}
    self.child_calls: dict[str, int] = {}
    self.root_requests: list[list[dict[str, Any]]] = []
    self.operations_by_name: dict[str, dict[str, Any]] = {}
    self.spawn_children: list[str] = ["dcf-auditor"]

  def has_active_credential(self, config: dict[str, Any]) -> bool:
    _ = config
    return True

  def ensure_child_controls(self, name: str) -> None:
    self.child_ready.setdefault(name, asyncio.Event())
    self.child_release.setdefault(name, asyncio.Event())
    self.child_cancelled.setdefault(name, asyncio.Event())
    self.child_calls.setdefault(name, 0)

  def normalize_messages(
    self, messages: list[dict[str, Any]], model_info: ModelInfo,
  ) -> list[dict[str, Any]]:
    _ = model_info
    return messages

  def build_request_params(self, **kwargs: Any) -> dict[str, Any]:
    return {"messages": copy.deepcopy(kwargs["messages"])}

  async def stream(self, client: Any, params: dict[str, Any]):
    first_message_dump = json.dumps(params["messages"][:1])
    for child_name in list(self.child_ready):
      if f"[bg-child:{child_name}]" in first_message_dump:
        self.child_calls[child_name] += 1
        yield StreamEvent(type="message_start", input_tokens=8)
        self.child_ready[child_name].set()
        try:
          await self.child_release[child_name].wait()
        except asyncio.CancelledError:
          self.child_cancelled[child_name].set()
          raise
        answer = f"Background finding from {child_name}: WACC is 8.75%."
        yield StreamEvent(type="text_delta", text=answer)
        yield StreamEvent(type="text_end", raw_block={"type": "text", "text": answer})
        yield StreamEvent(type="usage_update", output_tokens=6)
        yield StreamEvent(type="message_end", stop_reason="end_turn")
        return

    self.root_turn_calls += 1
    self.root_requests.append(copy.deepcopy(params["messages"]))
    yield StreamEvent(type="message_start", input_tokens=12)

    if self.root_turn_calls == 1:
      for idx, child_name in enumerate(self.spawn_children, start=1):
        self.ensure_child_controls(child_name)
        tool_input = {
          "operation": self.operations_by_name[child_name],
          "objective": f"[bg-child:{child_name}] Audit discount rate assumptions.",
          "background": True,
        }
        yield StreamEvent(
          type="tool_use_end",
          tool_id=f"spawn-{idx}",
          tool_name="run_agent",
          tool_input=tool_input,
          raw_block={
            "type": "tool_use",
            "id": f"spawn-{idx}",
            "name": "run_agent",
            "input": tool_input,
          },
        )
      yield StreamEvent(type="message_end", stop_reason="tool_use")
      return

    if self.root_turn_calls == 2:
      yield StreamEvent(type="text_delta", text="Working on foreground analysis...")
      self.root_blocking_started.set()
      await self.root_block.wait()
      yield StreamEvent(type="text_end", raw_block={"type": "text", "text": "Working on foreground analysis..."})
      yield StreamEvent(type="message_end", stop_reason="end_turn")
      return

    reply = "Synthesized answer incorporating background child completion."
    yield StreamEvent(type="text_delta", text=reply)
    yield StreamEvent(type="text_end", raw_block={"type": "text", "text": reply})
    yield StreamEvent(type="usage_update", output_tokens=9)
    yield StreamEvent(type="message_end", stop_reason="end_turn")


def _build_hi12_app(
  make_test_app: Any,
  tmp_path: Path,
  owner_session_host_policy: Any,
  *,
  spawn_children: list[str] | None = None,
) -> tuple[Any, _HI12StopPolicyProvider, Path]:
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name == "web_search" else None
  )
  owner_session_host_policy.get_read_capability = lambda name, _server: (
    "web.read/v1" if name == "web_search" else None
  )
  configure_server_policy(owner_session_host_policy)

  skills_dir = tmp_path / "skills"
  child_names = list(spawn_children or ["dcf-auditor"])
  for skill_name in child_names:
    _write_skill(
      skills_dir,
      skill_name,
      """
allowed_tools: []
mcp_tools: {}
semantic_metadata:
  required_context: []
  tool_refs: []
  capability_requirements: []
""",
      body="Audit assumptions and report concisely.",
    )
  loader = SkillLoader(skills_dir)
  operations_by_name = {
    item.snapshot.operation.name: item.snapshot.operation.model_dump(mode="json")
    for item in loader.list_callable_operations()
  }

  provider = _HI12StopPolicyProvider()
  provider.operations_by_name = operations_by_name
  provider.spawn_children = child_names
  for name in provider.spawn_children:
    provider.ensure_child_controls(name)

  transcript_dir = tmp_path / "transcripts"
  transcript_dir.mkdir(parents=True, exist_ok=True)
  session_logs_dir = tmp_path / "session_logs"
  session_logs_dir.mkdir(parents=True, exist_ok=True)

  app_holder: list[Any] = []
  latest_request: list[Any] = [None]
  spawn_errors: list[Any] = []

  async def _web_search(tool_input: dict[str, Any], **_kwargs: Any) -> tuple[dict[str, Any], None]:
    return {"evidence": str(tool_input)}, None

  def _make_dispatcher(event_log: EventLog, session_id: str, session: Any) -> ToolDispatcher:
    if session.agent_session_log is None:
      session.agent_session_log = AgentSessionLog(path=session_logs_dir / f"{session_id}.jsonl")

    req = latest_request[0]
    assert req is not None and req.capability_execution_resolver is not None
    assert req.capability_execution is not None

    runner_box: list[Any] = [None]

    class _RunnerProxy:
      def __getitem__(self, idx: int) -> AgentRunner:
        if idx != 0:
          raise IndexError(idx)
        runner = runner_box[0] or app_holder[0].state.test_state.runner
        assert isinstance(runner, AgentRunner)
        return runner

      def __bool__(self) -> bool:
        return True

      def __len__(self) -> int:
        return 1

    local_handlers: dict[str, Any] = {"web_search": _web_search}
    raw_run_agent = make_run_agent_handler(
      _RunnerProxy(),  # type: ignore[arg-type]
      parent_session=session,
      skill_loader=loader,
      tool_answerer=partial(
        answer_tool_question,
        catalog=product_tool_registration_composition().catalog,
        claim_signing_authority=None,
        storage_root=None,
        commercial_work_start=None,
      ),
      mcp_client=_NullMcpClient(),
      local_tool_handlers=local_handlers,
      needs_approval=lambda *_args: False,
      capability_execution_resolver=req.capability_execution_resolver,
    )

    local_handlers["run_agent"] = raw_run_agent
    disp = ToolDispatcher(
      capability_bind=req.capability_execution.bind,
      mcp_client=_NullMcpClient(),
      local_tool_handlers=local_handlers,
      event_log=event_log,
      session_id=session_id,
      role="owner",
      run_context=RunContext(
        user_id=str(session.user_id or "alice"),
        request_id=session_id,
        session_id=session_id,
        channel=str(session.channel or "web"),
        profile_name="analyst",
        registry_scope=NoRegistryScope(),
      ),
    )
    setattr(disp, "_runner_box", runner_box)
    return disp

  class _SessionLogAgentRunner(AgentRunner):
    def __init__(self, **kwargs: Any) -> None:
      sid = str(kwargs.get("session_id") or "sess")
      kwargs.setdefault("agent_session_log", AgentSessionLog(path=session_logs_dir / f"{sid}.jsonl"))
      kwargs.setdefault("workspace_dir", str(tmp_path))
      super().__init__(**kwargs)
      disp = kwargs.get("dispatcher")
      box = getattr(disp, "_runner_box", None)
      if isinstance(box, list) and box:
        box[0] = self

  app = make_test_app(
    provider=provider,
    runner_class=_SessionLogAgentRunner,
    dispatcher=_make_dispatcher,
    tool_definitions=[
      {
        "name": "run_agent",
        "description": "Spawn background or foreground child agent.",
        "input_schema": {"type": "object"},
      },
      {
        "name": "web_search",
        "description": "Search web.",
        "input_schema": {"type": "object"},
      },
    ],
    transcript_dir=transcript_dir,
  )
  orig_build_runtime = app.state.gateway_build_chat_runtime

  async def _wrapped_build_runtime(session: Any, request: Any, channel: Any, auth_manager: Any, **kw: Any) -> Any:
    latest_request[0] = request
    if session.agent_session_log is None:
      session.agent_session_log = AgentSessionLog(path=session_logs_dir / f"{session.session_id}.jsonl")
    return await orig_build_runtime(session, request, channel, auth_manager, **kw)

  for attr in dir(orig_build_runtime):
    if attr.startswith("_gateway_"):
      setattr(_wrapped_build_runtime, attr, getattr(orig_build_runtime, attr))
  app.state.gateway_build_chat_runtime = _wrapped_build_runtime
  setattr(provider, "spawn_errors", spawn_errors)
  app_holder.append(app)
  return app, provider, transcript_dir


def test_hi12_background_child_survives_turn_cancel_suppresses_auto_wake_and_folds_into_next_user_turn(
  make_test_app: Any,
  tmp_path: Path,
  owner_session_host_policy: Any,
) -> None:
  """HI-12 Rules 1, 2, 3, 4: cancel stops Turn 1, keeps background child alive, suppresses auto-turns, and folds completion into Turn 2."""
  async def case() -> None:
    app, provider, transcript_dir = _build_hi12_app(
      make_test_app, tmp_path, owner_session_host_policy, spawn_children=["dcf-auditor"],
    )
    try:
      async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
      ) as client:
        init_resp = await client.post("/api/chat/init", json={
          "api_key": "gateway-key", "user_id": "alice",
        })
        assert init_resp.status_code == 200
        info = init_resp.json()
        sid = info["session_id"]
        headers = {"Authorization": f"Bearer {info['session_token']}"}
        session = app.state.auth.session_store.get_session(sid)
        assert session is not None

        async def _run_turn_1() -> list[str]:
          chunks: list[str] = []
          async with client.stream(
            "POST",
            "/api/chat",
            headers=headers,
            json={
              "user_id": "alice",
              "messages": [{"role": "user", "content": "Launch the DCF audit in the background and analyze revenue."}],
            },
          ) as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
              if line:
                chunks.append(line)
          return chunks

        turn1_task = asyncio.create_task(_run_turn_1())
        wait_block = asyncio.create_task(provider.root_blocking_started.wait())
        done_first, _ = await asyncio.wait({turn1_task, wait_block}, timeout=5.0, return_when=asyncio.FIRST_COMPLETED)
        if turn1_task in done_first and not provider.root_blocking_started.is_set():
          wait_block.cancel()
          pytest.fail(f"Turn 1 exited early before blocking: chunks={await turn1_task} spawn_errors={getattr(provider, 'spawn_errors', [])}")
        await asyncio.wait_for(wait_block, timeout=5.0)
        assert getattr(provider, "spawn_errors", []) == [], f"run_agent failed: {getattr(provider, 'spawn_errors', [])} | msgs={provider.root_requests[-1]}"
        await asyncio.wait_for(provider.child_ready["dcf-auditor"].wait(), timeout=5.0)

        bg_runtime = get_session_background_runtime(session)
        assert bg_runtime is not None
        entries = bg_runtime.task_registry.list_tasks()
        assert len(entries) == 1
        child_entry = entries[0]
        assert child_entry.state == TaskState.RUNNING
        assert child_entry.agent_name == "dcf-auditor"

        # Stop Turn 1 via POST /api/chat/cancel (Rule 1 & Rule 2 & Rule 3).
        cancel_resp = await client.post("/api/chat/cancel", headers=headers, json={"session_id": sid})
        assert cancel_resp.status_code == 200
        cancel_body = cancel_resp.json()
        assert cancel_body["cancelled"] is True
        assert cancel_body["turn_state"] == "interrupted"
        assert len(cancel_body["background_work"]) == 1
        bg_item = cancel_body["background_work"][0]
        assert bg_item["id"] == child_entry.task_id
        assert bg_item["label"] == "dcf-auditor"
        assert isinstance(bg_item["started"], float)
        assert isinstance(bg_item["started_at"], float)

        await asyncio.wait_for(turn1_task, timeout=5.0)
        assert session.active_turn is None
        # Background child belongs to the session and is still RUNNING!
        assert child_entry.state == TaskState.RUNNING
        assert bg_runtime.agent_initiated_turns_suppressed is True

        # GET /api/chat/snapshot after Turn 1 stop exposes the running background work (Rule 3).
        snap_running = await client.get("/api/chat/snapshot", headers=headers)
        assert snap_running.status_code == 200
        snap_body = snap_running.json()
        assert snap_body["phase"] == "ended"
        assert snap_body["ended_reason"] == "interrupted"
        assert len(snap_body["background_work"]) == 1
        assert snap_body["background_work"][0]["id"] == child_entry.task_id

        # Subscribe to UserEventBus before releasing background child so we observe idle completion event.
        bus_sub = await app.state.user_event_bus.subscribe_entries("alice", control_run_id=sid, after_seq=0)
        try:
          provider.child_release["dcf-auditor"].set()
          assert child_entry.asyncio_task is not None
          await asyncio.wait_for(asyncio.shield(child_entry.asyncio_task), timeout=5.0)
          assert child_entry.state == TaskState.COMPLETED

          # Allow off-loop transcript task_completed hook to flush.
          await asyncio.sleep(0.05)

          # Rule 3: task_completed emitted to session history, bus, and transcript while idle.
          assert any(
            ev.get("type") == "task_completed" and ev.get("task_id") == child_entry.task_id
            for ev in session.event_history.snapshot()
          )
          transcript_lines = [
            json.loads(line)
            for line in (transcript_dir / f"{sid}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
          ]
          assert any(
            ev.get("type") == "task_completed" and ev.get("task_id") == child_entry.task_id
            for ev in transcript_lines
          )
        finally:
          await bus_sub.aclose()

        # Rule 4: NO background continuation turn auto-started, and runner-initiated turns are refused.
        assert session.active_turn is None
        assert provider.root_turn_calls == 2
        suppressed_resp = await client.post(
          "/api/chat",
          headers=headers,
          json={
            "user_id": "alice",
            "messages": [{"role": "user", "content": "auto wake"}],
            "metadata": {"agent_initiated": True},
          },
        )
        assert suppressed_resp.status_code == 409
        assert suppressed_resp.json()["detail"]["code"] == "agent_initiated_turns_suppressed"

        # Rule 4: Person's next turn receives the queued <untrusted-child-results> envelope and clears suppression!
        turn2_resp = await client.post(
          "/api/chat",
          headers=headers,
          json={
            "user_id": "alice",
            "messages": [{"role": "user", "content": "What did the background check find?"}],
          },
        )
        assert turn2_resp.status_code == 200
        await asyncio.sleep(0.02)
        assert provider.root_turn_calls == 3
        turn2_messages_dump = json.dumps(provider.root_requests[-1])
        assert "<untrusted-child-results" in turn2_messages_dump
        assert "WACC is 8.75%" in turn2_messages_dump
        assert bg_runtime.agent_initiated_turns_suppressed is False

        snap_done = await client.get("/api/chat/snapshot", headers=headers)
        assert snap_done.status_code == 200
        assert snap_done.json()["background_work"] == []
    finally:
      for ev in provider.child_release.values():
        ev.set()
      provider.root_block.set()
      await app.state.user_event_bus.shutdown()

  asyncio.run(case())


def test_hi12_idle_background_interrupt_by_name_and_id_cancels_child_and_descendants(
  make_test_app: Any,
  tmp_path: Path,
  owner_session_host_policy: Any,
) -> None:
  """HI-12 Rules 3 & 5: POST /api/chat/background/{id_or_name}/interrupt works with NO active foreground turn and cancels nested descendants."""
  async def case() -> None:
    app, provider, _transcript_dir = _build_hi12_app(
      make_test_app,
      tmp_path,
      owner_session_host_policy,
      spawn_children=["alpha-worker", "beta-worker"],
    )
    grandchild_cancelled = asyncio.Event()

    async def _grandchild_coro() -> None:
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        grandchild_cancelled.set()
        raise

    grandchild_task: asyncio.Task[None] | None = None
    try:
      async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
      ) as client:
        init_resp = await client.post("/api/chat/init", json={
          "api_key": "gateway-key", "user_id": "alice",
        })
        info = init_resp.json()
        sid = info["session_id"]
        headers = {"Authorization": f"Bearer {info['session_token']}"}
        session = app.state.auth.session_store.get_session(sid)
        assert session is not None

        async def _consume_turn_1() -> list[str]:
          lines: list[str] = []
          async with client.stream(
            "POST",
            "/api/chat",
            headers=headers,
            json={
              "user_id": "alice",
              "messages": [{"role": "user", "content": "Start alpha and beta checks in the background."}],
            },
          ) as resp:
            async for line in resp.aiter_lines():
              if line:
                lines.append(line)
          return lines

        turn1_task = asyncio.create_task(_consume_turn_1())
        wait_block = asyncio.create_task(provider.root_blocking_started.wait())
        done_first, _ = await asyncio.wait({turn1_task, wait_block}, timeout=5.0, return_when=asyncio.FIRST_COMPLETED)
        if turn1_task in done_first and not provider.root_blocking_started.is_set():
          wait_block.cancel()
          pytest.fail(f"Turn 1 exited early before blocking: lines={await turn1_task} spawn_errors={getattr(provider, 'spawn_errors', [])}")
        await asyncio.wait_for(wait_block, timeout=5.0)
        assert getattr(provider, "spawn_errors", []) == [], f"run_agent failed: {getattr(provider, 'spawn_errors', [])} | msgs={provider.root_requests[-1]}"
        await asyncio.wait_for(provider.child_ready["alpha-worker"].wait(), timeout=5.0)
        await asyncio.wait_for(provider.child_ready["beta-worker"].wait(), timeout=5.0)

        bg_runtime = get_session_background_runtime(session)
        assert bg_runtime is not None
        by_name = {entry.agent_name: entry for entry in bg_runtime.task_registry.list_tasks()}
        alpha = by_name["alpha-worker"]
        beta = by_name["beta-worker"]

        # Attach a live nested grandchild under alpha-worker's child registry (Rule 5).
        child_reg = bg_runtime.task_registry._child_registries.get(alpha.task_id)
        if child_reg is None:
          child_reg = TaskRegistry()
          child_reg.bind_owner(
            RegistryOwner(
              job_id=alpha.task_id,
              tenant=lambda: None,
              inbox=alpha.message_inbox,
              parent=bg_runtime.task_registry,
              spill_sink=None,
            )
          )
        grandchild_entry = child_reg.register(
          "background_agent",
          "alpha_grandchild",
          task_id="grandchild_1",
        )
        grandchild_task = asyncio.create_task(_grandchild_coro())
        await asyncio.sleep(0)
        grandchild_entry.asyncio_task = grandchild_task
        child_reg.transition("grandchild_1", TaskState.RUNNING)
        assert grandchild_entry.state == TaskState.RUNNING

        # Cancel foreground Turn 1 so session.active_turn is None.
        cancel_resp = await client.post("/api/chat/cancel", headers=headers, json={"session_id": sid})
        assert cancel_resp.status_code == 200
        await asyncio.wait_for(turn1_task, timeout=5.0)
        assert session.active_turn is None

        # With NO active foreground turn, interrupt alpha-worker BY NAME!
        stop_alpha = await client.post(
          "/api/chat/background/alpha-worker/interrupt",
          headers=headers,
        )
        assert stop_alpha.status_code == 200
        assert stop_alpha.json() == {"task_id": alpha.task_id, "interrupt_requested": True}
        assert alpha.asyncio_task is not None
        await asyncio.wait_for(asyncio.shield(alpha.asyncio_task), timeout=5.0)
        await asyncio.wait_for(grandchild_cancelled.wait(), timeout=5.0)
        assert alpha.state == TaskState.INTERRUPTED
        # Sibling beta_worker is untouched and still RUNNING!
        assert beta.state == TaskState.RUNNING

        # Now interrupt beta_worker BY ID while still idle!
        stop_beta = await client.post(
          f"/api/chat/background/{beta.task_id}/interrupt",
          headers=headers,
        )
        assert stop_beta.status_code == 200
        assert stop_beta.json() == {"task_id": beta.task_id, "interrupt_requested": True}
        assert beta.asyncio_task is not None
        await asyncio.wait_for(asyncio.shield(beta.asyncio_task), timeout=5.0)
        assert beta.state == TaskState.INTERRUPTED

        snap = await client.get("/api/chat/snapshot", headers=headers)
        assert snap.status_code == 200
        assert snap.json()["background_work"] == []
    finally:
      if grandchild_task is not None and not grandchild_task.done():
        grandchild_task.cancel()
      for ev in provider.child_release.values():
        ev.set()
      provider.root_block.set()
      await app.state.user_event_bus.shutdown()

  asyncio.run(case())


def test_hi12_foreground_stop_and_session_close_or_expiry_cancel_owned_subtrees(
  make_test_app: Any,
  tmp_path: Path,
  owner_session_host_policy: Any,
) -> None:
  """HI-12 Rules 1 & 5: foreground stop cancels ephemeral child subtrees; session close and expiry cancel session background tasks."""
  async def case() -> None:
    app = make_test_app()
    configure_server_policy(owner_session_host_policy)

    async def _sleep_forever(cancelled_ev: asyncio.Event) -> None:
      try:
        await asyncio.Event().wait()
      except asyncio.CancelledError:
        cancelled_ev.set()
        raise

    fg_grandchild_cancelled = asyncio.Event()
    bg_close_cancelled = asyncio.Event()
    bg_expire_cancelled = asyncio.Event()
    spawned_tasks: list[asyncio.Task[None]] = []
    try:
      async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
      ) as client:
        # 1. Session 1: foreground child + grandchild vs background child, then POST /api/chat/close.
        r1 = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": "alice"})
        info1 = r1.json()
        s1 = app.state.auth.session_store.get_session(info1["session_id"])
        assert s1 is not None
        bg1 = ensure_session_background_runtime(s1)

        fg_grandchild_task = asyncio.create_task(_sleep_forever(fg_grandchild_cancelled))
        bg_task_1 = asyncio.create_task(_sleep_forever(bg_close_cancelled))
        spawned_tasks.extend([fg_grandchild_task, bg_task_1])
        await asyncio.sleep(0)

        # Foreground child links its child_registry to parent WITHOUT a _tasks entry (runner_sub_agents._bind_child_registry).
        fg_child_reg = TaskRegistry()
        fg_child_reg.bind_owner(
          RegistryOwner(
            job_id="fg_1",
            tenant=lambda: None,
            inbox=None,
            parent=bg1.task_registry,
            spill_sink=None,
          )
        )
        fg_gc_entry = fg_child_reg.register("background_agent", "fg_grandchild", task_id="fg_gc_1")
        fg_gc_entry.asyncio_task = fg_grandchild_task
        fg_child_reg.transition("fg_gc_1", TaskState.RUNNING)

        bg_entry_1 = bg1.task_registry.register("background_agent", "bg_survivor", task_id="bg_1")
        bg_entry_1.asyncio_task = bg_task_1
        bg1.task_registry.transition("bg_1", TaskState.RUNNING)

        # Foreground stop cancels fg_1's subtree (fg_gc_1), leaving session-owned bg_1 running.
        bg1.cancel_foreground_child_subtrees()
        await asyncio.wait_for(fg_grandchild_cancelled.wait(), timeout=2.0)
        assert not bg_close_cancelled.is_set()

        # Ending the conversation via POST /api/chat/close cancels bg_1 (Rule 5).
        close_resp = await client.post(
          "/api/chat/close",
          headers={"Authorization": f"Bearer {info1['session_token']}"},
          json={},
        )
        assert close_resp.status_code == 200
        await asyncio.wait_for(bg_close_cancelled.wait(), timeout=2.0)

        # 2. Session 2: TTL expiry cancels live session background tasks (Rule 5).
        r2 = await client.post("/api/chat/init", json={"api_key": "gateway-key", "user_id": "alice"})
        info2 = r2.json()
        s2 = app.state.auth.session_store.get_session(info2["session_id"])
        assert s2 is not None
        bg2 = ensure_session_background_runtime(s2)
        bg_task_2 = asyncio.create_task(_sleep_forever(bg_expire_cancelled))
        spawned_tasks.append(bg_task_2)
        await asyncio.sleep(0)
        bg_entry_2 = bg2.task_registry.register("background_agent", "bg_expiring", task_id="bg_2")
        bg_entry_2.asyncio_task = bg_task_2
        bg2.task_registry.transition("bg_2", TaskState.RUNNING)

        s2.expires_at = 1
        await app.state.auth.session_store.expire_session_async(s2.session_id)
        await asyncio.wait_for(bg_expire_cancelled.wait(), timeout=2.0)
    finally:
      for t in spawned_tasks:
        if not t.done():
          t.cancel()
      await asyncio.gather(*spawned_tasks, return_exceptions=True)
      await app.state.user_event_bus.shutdown()

  asyncio.run(case())
