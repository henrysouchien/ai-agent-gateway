"""An agent tool's call into a product route presents the gateway's delegated bearer.

The dispatcher injects `session_token` into MCP meta for the servers that call back
into product routes. For a gateway-minted session that bearer is the session's
delegated tool-callback token (`purpose=agent_tool_callback`, one per turn), so the
route knows an agent called; a session without an issuer (a runtime child restored
from launch secrets) presents its own token, whose stored purpose names the runtime.
Design: docs/design/agent-tool-callback-caller-kind-2026-11-06.md (C1 0fd2b3c7).
"""
from __future__ import annotations

import asyncio
import hashlib
import threading
from functools import partial
from typing import Any, Mapping

import jwt
import pytest

from agent_gateway.approval_policy import RunContext
from agent_gateway.mcp_client import McpClientManager
from agent_gateway.registry_scope import RegistryScope
from agent_gateway.session import (
  AGENT_TOOL_CALLBACK_PURPOSE,
  AuthManager,
  JWT_ALGORITHM,
  SessionStore,
)
from agent_gateway.tool_dispatcher import ToolDispatcher
from gateway_test_support.autonomous_launch_test_support import TEST_CAPABILITY_BIND
from gateway_test_support.host_policy import owner_session_host_policy  # noqa: F401
from gateway_test_support.mcp_meta_transport import AnsweredMcpReporting

_JWT_SECRET = "jwt-secret-with-at-least-32-bytes"
_SERVER = "portfolio-producers-mcp"
_TOOL = "record_model_acceptance_decision"


class _CallbackMcp(AnsweredMcpReporting, McpClientManager):
  def __init__(self) -> None:
    super().__init__(config_path=None)
    self.metas: list[dict[str, Any] | None] = []

  def is_mcp_tool(self, name: str) -> bool:
    return name == _TOOL

  def get_server_for_tool(self, name: str) -> str | None:
    return _SERVER if name == _TOOL else None

  async def call_tool(
    self,
    name: str,
    tool_input: object,
    meta: dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[object | None, dict[str, object] | None]:
    _ = tool_input, abort_event, gateway_session, allow_uncertain_replay, trusted_dispatch_scope
    self.metas.append(meta)
    return {"ok": True}, None

  def get_tool_definitions(self) -> list[dict[str, Any]]:
    return []


def _dispatcher(session, mcp: _CallbackMcp, *, request_id: str) -> ToolDispatcher:
  return ToolDispatcher(
    capability_bind=TEST_CAPABILITY_BIND,
    mcp_client=mcp,
    session_id=session.session_id,
    user_id=session.user_id,
    risk_user_id=session.risk_user_id,
    channel="excel",
    role="owner",
    mcp_meta_inject_servers=frozenset({_SERVER}),
    session=session,
    run_context=RunContext(
      user_id=session.user_id, request_id=request_id, session_id=session.session_id,
      channel="excel", registry_scope=RegistryScope("run", "test-run", "/tmp/test-store"),
    ),
  )


def _dispatch(dispatcher: ToolDispatcher, call_id: str) -> None:
  result, error = asyncio.run(
    dispatcher.dispatch(call_id, _TOOL, {}, advertised_tool_names=frozenset({_TOOL}))
  )
  assert error is None, error
  assert result == {"ok": True}


def test_meta_carries_the_delegated_bearer_once_per_turn(owner_session_host_policy) -> None:  # noqa: F811
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  session.channel = "excel"
  session.caller_kind = "human"
  own = auth.issue_token(session)
  mcp = _CallbackMcp()

  turn_one = _dispatcher(session, mcp, request_id="turn-1")
  _dispatch(turn_one, "call-1")
  _dispatch(turn_one, "call-2")
  _dispatch(_dispatcher(session, mcp, request_id="turn-2"), "call-3")

  bearers = [meta["session_token"] for meta in mcp.metas if meta is not None]
  assert len(bearers) == 3
  assert own not in bearers
  assert bearers[0] == bearers[1] != bearers[2]
  for bearer, turn in zip(bearers, ("turn-1", "turn-1", "turn-2")):
    claims = jwt.decode(bearer, _JWT_SECRET, algorithms=[JWT_ALGORITHM])
    assert claims["purpose"] == AGENT_TOOL_CALLBACK_PURPOSE
    assert claims["turn_id"] == turn
    assert (claims["user_id"], claims["risk_user_id"], claims["role"]) == ("alice", 101, "owner")
    verified, kind = auth.verify_token_caller_kind(bearer)
    assert verified is session and kind == "agent"
  assert auth.verify_token_caller_kind(own)[1] == "human"
  assert mcp.metas[0] is not None and mcp.metas[0]["user_id"] == "101"


def test_a_session_without_an_issuer_presents_its_own_token(owner_session_host_policy) -> None:  # noqa: F811
  """A runtime child restored from launch secrets: no issuer, its own token (whose
  stored purpose already names the runtime)."""
  store = SessionStore(ttl=3600)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  session.session_token = "launch-secret-token"
  assert session.tool_callback_token_issuer is None
  mcp = _CallbackMcp()

  _dispatch(_dispatcher(session, mcp, request_id="turn-1"), "call-1")

  assert mcp.metas[0] is not None
  assert mcp.metas[0]["session_token"] == "launch-secret-token"


@pytest.mark.parametrize("turn_id", ["", "   "])
def test_an_empty_turn_id_cannot_mint(turn_id: str) -> None:
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  with pytest.raises(ValueError, match="turn id"):
    asyncio.run(auth.issue_tool_callback_token(session, turn_id=turn_id))


def test_each_new_callback_bearer_is_stated_to_the_registrar_once(owner_session_host_policy) -> None:  # noqa: F811
  """A placed runtime's edge routes the bearer only by the hash the runtime states."""
  import hashlib

  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  stated: list[tuple[str, int]] = []
  auth.bind_tool_callback_registrar(lambda token_hash, expires_at: stated.append((token_hash, expires_at)))
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  session.channel = "excel"
  session.caller_kind = "human"
  auth.issue_token(session)
  mcp = _CallbackMcp()

  turn_one = _dispatcher(session, mcp, request_id="turn-1")
  _dispatch(turn_one, "call-1")
  _dispatch(turn_one, "call-2")
  _dispatch(_dispatcher(session, mcp, request_id="turn-2"), "call-3")

  bearers = [meta["session_token"] for meta in mcp.metas if meta is not None]
  assert [token_hash for token_hash, _ in stated] == [
    hashlib.sha256(bearer.encode()).hexdigest() for bearer in (bearers[0], bearers[2])
  ]


class _ModuleView:
  """A module as `agent_gateway.session` sees it, with some of its names replaced."""

  def __init__(self, module: Any, **replaced: Any) -> None:
    self._module = module
    self.__dict__.update(replaced)

  def __getattr__(self, name: str) -> Any:
    return getattr(self._module, name)


class _EdgeBindings:
  """What the edge would route: each stated hash and its expiry, against the session's clock."""

  def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    import agent_gateway.session as session_module

    self.now = 1_800_000_000.0
    self.expiry: dict[str, int] = {}
    self.statements: list[str] = []
    self.keeper_waiting = False
    monkeypatch.setattr(session_module, "time", _ModuleView(time, time=lambda: self.now))
    monkeypatch.setattr(session_module, "asyncio", _ModuleView(asyncio, sleep=self._sleep))

  def state(self, token_hash: str, expires_at: int) -> None:
    self.statements.append(token_hash)
    self.expiry[token_hash] = expires_at

  def remaining(self, bearer: str) -> float:
    import hashlib

    return self.expiry[hashlib.sha256(bearer.encode()).hexdigest()] - self.now

  async def _sleep(self, seconds: float) -> None:
    """The session's own waits follow this clock; a waiter says so each time it finds nothing due."""
    wake = self.now + seconds
    while True:
      self.keeper_waiting = True
      await asyncio.sleep(0)
      if self.now >= wake:
        return

  async def advance(self, seconds: float) -> None:
    """Move the clock and return once the in-flight keeper has acted on it and waits again."""
    self.now += seconds
    self.keeper_waiting = False

    async def settled() -> None:
      while not self.keeper_waiting:
        await asyncio.sleep(0)

    # Only a failure bound: with no keeper running nothing ever settles.
    await asyncio.wait_for(settled(), timeout=5)


def test_a_turn_longer_than_the_session_hint_keeps_its_bearer_bound(monkeypatch: pytest.MonkeyPatch) -> None:
  """The edge refuses a bearer past the expiry the runtime stated for it. A build turn ran 86
  minutes on a session whose 60-minute client hint had been stated as that expiry, and every
  research callback after the hint was refused `unrouted_bearer`."""
  edge = _EdgeBindings(monkeypatch)
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  auth.bind_tool_callback_registrar(edge.state)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")

  uses = range(0, 3 * 3600 + 1, 300)

  async def long_turn() -> None:
    for _ in uses:
      bearer = await auth.issue_tool_callback_token(session, turn_id="turn-1")
      assert edge.remaining(bearer) >= 1800
      edge.now += 300

  asyncio.run(long_turn())
  assert len(set(edge.statements)) == 1, "one turn presents one bearer"
  # Each statement is a round trip to the edge, so a use restates only a binding that is running out.
  assert len(edge.statements) < len(uses) // 4

  # A turn begun after the session's hint has passed is bound too.
  assert edge.now > session.expires_at
  assert edge.remaining(asyncio.run(auth.issue_tool_callback_token(session, turn_id="turn-2"))) >= 1800


class _HoursLongCallbackMcp(_CallbackMcp):
  """One tool call that stays in flight for six hours and looks at its bearer's binding throughout."""

  def __init__(self, edge: _EdgeBindings) -> None:
    super().__init__()
    self._edge = edge
    self.remaining: list[float] = []

  async def call_tool(
    self,
    name: str,
    tool_input: object,
    meta: dict[str, Any] | None = None,
    abort_event: asyncio.Event | None = None,
    gateway_session: object | None = None,
    allow_uncertain_replay: bool = True,
    trusted_dispatch_scope: Mapping[str, object] | None = None,
  ) -> tuple[object | None, dict[str, object] | None]:
    _ = name, tool_input, abort_event, gateway_session, allow_uncertain_replay, trusted_dispatch_scope
    assert meta is not None
    self.metas.append(meta)
    for _step in range(6 * 3600 // 300):
      await self._edge.advance(300)
      self.remaining.append(self._edge.remaining(meta["session_token"]))
    return {"ok": True}, None


def test_a_tool_call_in_flight_longer_than_its_binding_stays_bound(
  owner_session_host_policy, monkeypatch: pytest.MonkeyPatch,  # noqa: F811
) -> None:
  """An MCP tool call has no deadline, and the dispatcher restates a bearer only when it
  dispatches: a call that calls back hours after it began must still find its bearer routed."""
  edge = _EdgeBindings(monkeypatch)
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  auth.bind_tool_callback_registrar(edge.state)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  session.channel = "excel"
  session.caller_kind = "human"
  auth.issue_token(session)
  mcp = _HoursLongCallbackMcp(edge)
  dispatcher = _dispatcher(session, mcp, request_id="turn-1")

  async def one_call() -> bool:
    result, error = await dispatcher.dispatch("call-1", _TOOL, {}, advertised_tool_names=frozenset({_TOOL}))
    assert error is None, error
    assert result == {"ok": True}
    # The call is over: nothing of it may still be waiting to restate the binding.
    edge.keeper_waiting = False
    for _ in range(50):
      await asyncio.sleep(0)
    return edge.keeper_waiting

  keeper_outlived_the_call = asyncio.run(one_call())

  assert len(mcp.remaining) == 72 and min(mcp.remaining) >= 1800
  assert len(set(edge.statements)) == 1
  assert not keeper_outlived_the_call


def test_a_refused_registration_mints_nothing_and_the_next_call_retries() -> None:
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  attempts: list[str] = []

  def refuse(token_hash: str, expires_at: int) -> None:
    attempts.append(token_hash)
    raise RuntimeError("callback bearer registration refused: 401")

  auth.bind_tool_callback_registrar(refuse)
  for _ in range(2):
    with pytest.raises(RuntimeError, match="refused"):
      asyncio.run(auth.issue_tool_callback_token(session, turn_id="turn-1"))
  assert len(attempts) == 2 and session.tool_callback_tokens == {}


def _placed_session(registrar) -> tuple[AuthManager, Any]:
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  auth.bind_tool_callback_registrar(registrar)
  session = store.create_session(api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner")
  session.channel = "excel"
  session.caller_kind = "human"
  auth.issue_token(session)
  return auth, session


def test_the_event_loop_keeps_serving_while_a_dispatch_waits_for_the_edge(
  owner_session_host_policy,  # noqa: F811
) -> None:
  """The registration is a round trip to the edge, which also proxies every stream of the
  runtime. Made on the event loop it froze every turn, tool and the health probe of the
  process for as long as the edge took to answer (2026-11-17)."""
  from agent_gateway.callback_bearer_registration import CallbackBearerRegistrationError

  reached_edge = threading.Event()
  edge_answers = threading.Event()

  def register(token_hash: str, expires_at: int) -> None:
    _ = token_hash, expires_at
    reached_edge.set()
    # The edge answers only when another coroutine of the loop says so. The bound is a
    # failure bound: a loop that cannot run that coroutine is refused here instead of hanging.
    if not edge_answers.wait(timeout=30):
      raise CallbackBearerRegistrationError("the edge never answered: the event loop was not serving")

  _auth, session = _placed_session(register)
  mcp = _CallbackMcp()
  dispatcher = _dispatcher(session, mcp, request_id="turn-1")

  async def scenario() -> tuple[bool, list[dict[str, Any] | None], Any]:
    dispatch = asyncio.create_task(
      dispatcher.dispatch("call-1", _TOOL, {}, advertised_tool_names=frozenset({_TOOL})),
    )
    while not reached_edge.is_set():
      await asyncio.sleep(0)
    # This coroutine is running while the registration is still in flight.
    in_flight = not dispatch.done()
    sent_before_bound = list(mcp.metas)
    edge_answers.set()
    return in_flight, sent_before_bound, await dispatch

  in_flight, sent_before_bound, (result, error) = asyncio.run(scenario())

  assert in_flight, "the loop served nothing until the registration returned"
  assert sent_before_bound == [], "the call was sent before the edge bound its bearer"
  assert error is None and result == {"ok": True}
  assert len(mcp.metas) == 1 and mcp.metas[0] is not None
  assert mcp.metas[0]["session_token"] in session.tool_callback_tokens.values()


def test_a_dispatch_whose_registration_is_refused_raises_it_and_sends_no_call(
  owner_session_host_policy,  # noqa: F811
) -> None:
  from agent_gateway.callback_bearer_registration import CallbackBearerRegistrationError

  attempts: list[str] = []

  def refuse(token_hash: str, expires_at: int) -> None:
    _ = expires_at
    attempts.append(token_hash)
    raise CallbackBearerRegistrationError("callback bearer registration refused: 401 unauthorized")

  _auth, session = _placed_session(refuse)
  mcp = _CallbackMcp()
  dispatcher = _dispatcher(session, mcp, request_id="turn-1")

  for call_id in ("call-1", "call-2"):
    with pytest.raises(CallbackBearerRegistrationError, match="refused: 401"):
      asyncio.run(dispatcher.dispatch(call_id, _TOOL, {}, advertised_tool_names=frozenset({_TOOL})))

  # No call left without a bound bearer, nothing was kept, and the second call asked again.
  assert mcp.metas == []
  assert session.tool_callback_tokens == {} and session.tool_callback_binding_expiry == {}
  assert len(attempts) == 2 and len(set(attempts)) == 1


@pytest.mark.parametrize("refused", [False, True])
def test_calls_of_one_turn_in_flight_together_share_one_statement(refused: bool) -> None:
  """A turn's first tool batch dispatches its calls together; they state one bearer once and
  share its outcome."""
  reached_edge = threading.Event()
  edge_answers = threading.Event()
  stated: list[str] = []

  def register(token_hash: str, expires_at: int) -> None:
    _ = expires_at
    stated.append(token_hash)
    reached_edge.set()
    if not edge_answers.wait(timeout=30):
      raise RuntimeError("the edge never answered: the event loop was not serving")
    if refused:
      raise RuntimeError("callback bearer registration refused: 503")

  auth, session = _placed_session(register)

  async def scenario() -> list[Any]:
    calls = [
      asyncio.create_task(auth.issue_tool_callback_token(session, turn_id="turn-1")) for _ in range(3)
    ]
    while not reached_edge.is_set():
      await asyncio.sleep(0)
    for _ in range(20):  # let every call reach the statement in flight
      await asyncio.sleep(0)
    edge_answers.set()
    return await asyncio.gather(*calls, return_exceptions=True)

  outcomes = asyncio.run(scenario())

  assert len(stated) == 1
  if refused:
    assert [str(outcome) for outcome in outcomes] == ["callback bearer registration refused: 503"] * 3
    assert session.tool_callback_tokens == {}
    # Nothing was kept, so the next call states the bearer again.
    with pytest.raises(RuntimeError, match="refused: 503"):
      asyncio.run(auth.issue_tool_callback_token(session, turn_id="turn-1"))
    assert len(stated) == 2 and len(set(stated)) == 1
  else:
    assert len(set(outcomes)) == 1 and session.tool_callback_tokens == {"turn-1": outcomes[0]}
    assert stated == [hashlib.sha256(outcomes[0].encode()).hexdigest()]


class _ChildSpawningRunner:
  """The parent runner a `run_agent` call spawns its child on; it keeps the child's dispatcher."""

  def __init__(self, capability_execution: Any) -> None:
    from types import SimpleNamespace

    from agent_gateway.containment_settings import ContainmentSettings
    from agent_gateway.registry_scope import NoRegistryScope
    from gateway_test_support.run_context_test_support import run_context_for_test

    self.capability_execution = capability_execution
    self._containment = ContainmentSettings()
    self._full_session_id = "bg_0"
    self._spill_dir_provider = None
    self._dispatcher = SimpleNamespace(
      run_context=run_context_for_test(profile_name="analyst", registry_scope=NoRegistryScope()),
    )
    self.child_dispatchers: list[ToolDispatcher] = []

  async def spawn_sub_agent(self, task: str, **kwargs: Any):
    from gateway_test_support.child_task_result import succeeded_child_task_result

    _ = task
    self.child_dispatchers.append(kwargs["dispatcher"])
    return succeeded_child_task_result(kwargs), None

  def _get_tool_definitions(self) -> list[dict[str, str]]:
    return []


def test_an_autonomous_run_and_its_child_present_the_bearer_the_edge_bound(
  owner_session_host_policy,  # noqa: F811
) -> None:
  """An autonomous run is handed its session bearer and has no issuer in its own process, so
  the run and the children it spawns present that bearer on every callback. The gateway that
  minted it states it before the run starts; every callback of the run was refused 401
  `unrouted_bearer` while nobody did (2026-11-18)."""
  from agent.autonomous.launch_admission import answer_tool_question
  from api.product_tool_registration import product_tool_registration_composition
  from agent_gateway.sub_agent import make_run_agent_handler
  from gateway_test_support.capability_execution_test_support import stub_capability_execution_resolver

  stated: list[str] = []
  store = SessionStore(ttl=3600)
  auth = AuthManager(secret=_JWT_SECRET, valid_keys={"gateway-key"}, session_store=store)
  auth.bind_tool_callback_registrar(lambda token_hash, expires_at: stated.append(token_hash))
  # The session the launch authority built: registered by the issuer, not before.
  gateway_side = SessionStore(ttl=3600).create_session(
    api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner",
  )
  # The run's own process restores the session from its signed launch and the bearer from the
  # launch pipe; it holds no issuer.
  run_side = SessionStore(ttl=3600).create_session(
    api_key_hash="hash", user_id="alice", risk_user_id=101, role="owner",
  )
  run_side.channel = "excel"
  resolver = stub_capability_execution_resolver()
  runner = _ChildSpawningRunner(resolver.resolve("session.driver"))
  mcp = _CallbackMcp()

  async def scenario() -> None:
    run_side.session_token = await auth.issue_autonomous_session_token(gateway_side)
    try:
      assert run_side.tool_callback_token_issuer is None
      result, error = await _dispatcher(run_side, mcp, request_id="turn-1").dispatch(
        "root-call", _TOOL, {}, advertised_tool_names=frozenset({_TOOL}),
      )
      assert error is None, error
      handler = make_run_agent_handler(
        [runner],
        parent_session=run_side,
        tool_answerer=partial(
          answer_tool_question, catalog=product_tool_registration_composition().catalog,
          claim_signing_authority=None, storage_root=None, commercial_work_start=None,
        ),
        skill_loader=None,
        mcp_client=mcp,
        mcp_meta_inject_servers=frozenset({_SERVER}),
        local_tool_handlers={},
        capability_execution_resolver=resolver,
      )
      result, error = await handler({"background": False, "objective": "Read the thesis"})
      assert error is None, error
      result, error = await runner.child_dispatchers[0].dispatch(
        "child-call", _TOOL, {}, advertised_tool_names=frozenset({_TOOL}),
      )
      assert error is None, error
    finally:
      await auth.expire_autonomous_session(gateway_side.session_id)

  asyncio.run(scenario())

  presented = [meta["session_token"] for meta in mcp.metas if meta is not None]
  assert len(presented) == 2
  assert stated and {hashlib.sha256(bearer.encode()).hexdigest() for bearer in presented} == set(stated)


def test_the_registrar_exists_only_for_a_locally_placed_runtime() -> None:
  from agent_gateway.callback_bearer_registration import build_callback_bearer_registrar, callback_bearers_url

  assert build_callback_bearer_registrar({}) is None
  assert callback_bearers_url("http://127.0.0.1:47123/egress/approvals") == (
    "http://127.0.0.1:47123/egress/callback-bearers"
  )


def test_keep_session_bearer_bound_restates_interactive_session_token_during_long_turn(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  import time
  from agent_gateway import session as session_mod

  monkeypatch.setattr(session_mod, "_TOOL_CALLBACK_BINDING_RECHECK_SECONDS", 0.02)
  store = session_mod.SessionStore(ttl=3600)
  auth = session_mod.AuthManager("k" * 64, set(), store)
  stated: list[tuple[str, int]] = []
  auth.bind_tool_callback_registrar(lambda token_hash, expires_at: stated.append((token_hash, expires_at)))

  sess = store.create_session("api_key_hash", user_id="1")
  token = auth.issue_token(sess)
  sess.session_token = token
  expected_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

  async def _scenario() -> None:
    async with auth.keep_session_bearer_bound(sess):
      await asyncio.sleep(0.07)
    count_after_exit = len(stated)
    await asyncio.sleep(0.06)
    assert len(stated) == count_after_exit

  asyncio.run(_scenario())
  assert len(stated) >= 2
  assert all(h == expected_hash for h, _ in stated)
  assert all(exp > int(time.time()) + 3600 for _, exp in stated)
