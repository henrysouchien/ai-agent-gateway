import asyncio
from functools import partial
from agent.autonomous.launch_admission import answer_tool_question
from api.product_tool_registration import product_tool_registration_composition
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = Path(__file__).resolve().parents[1]
if str(PKG_DIR) not in sys.path:
  sys.path.insert(0, str(PKG_DIR))

from hank_model_transport.capability_execution import BoundCapabilityExecution  # noqa: E402
from agent_gateway.containment_settings import ContainmentSettings  # noqa: E402
from agent_gateway.registry_scope import NoRegistryScope  # noqa: E402
from agent_gateway.sub_agent import (  # noqa: E402
  _effective_mcp_session_inject_servers,
  make_run_agent_handler,
)
from gateway_test_support.capability_execution_test_support import (  # noqa: E402
  stub_capability_execution_resolver,
)
from gateway_test_support.child_task_result import succeeded_child_task_result
from gateway_test_support.host_policy import owner_session_host_policy
from gateway_test_support.run_context_test_support import run_context_for_test


def _run(coro):
  return asyncio.run(coro)


async def _dummy_tool(_tool_input, **_kwargs):
  return {"ok": True}, None


class _StubMcpClient:
  def is_mcp_tool(self, _name: str) -> bool:
    return False

  def get_server_for_tool(self, _name: str) -> str | None:
    return None

  async def call_tool(self, _name: str, _tool_input: dict[str, Any]):
    raise AssertionError("unexpected MCP tool dispatch")


class _StubRunner:
  capability_execution: BoundCapabilityExecution
  _containment = ContainmentSettings()

  def __init__(self) -> None:
    self._full_session_id = "session-sub-agent"
    self._spill_dir_provider = None
    self.calls: list[dict[str, Any]] = []
    # sub_agent reads the child's scope from the parent's declared run_context.
    self._dispatcher = SimpleNamespace(
      run_context=run_context_for_test(profile_name="analyst", registry_scope=NoRegistryScope()),
    )

  async def spawn_sub_agent(self, task: str, **kwargs: Any):
    self.calls.append({"task": task, **kwargs})
    return succeeded_child_task_result(kwargs), None

  def _get_tool_definitions(self) -> list[dict[str, str]]:
    return [{"name": "file_read"}]


def test_make_run_agent_handler_bounds_session_injection_to_admitted_scope(
  owner_session_host_policy,
) -> None:
  owner_session_host_policy.get_local_tool_effect = lambda name: (
    "read" if name == "file_read" else None
  )
  runner = _StubRunner()
  capability_execution_resolver = stub_capability_execution_resolver()
  runner.capability_execution = capability_execution_resolver.resolve("session.driver")
  handler = make_run_agent_handler(
    [runner],
    tool_answerer=partial(answer_tool_question, catalog=product_tool_registration_composition().catalog, claim_signing_authority=None, storage_root=None, commercial_work_start=None),
    skill_loader=None,
    mcp_client=_StubMcpClient(),
    mcp_session_inject_servers={"browser"},
    local_tool_handlers={"file_read": _dummy_tool},
    capability_execution_resolver=capability_execution_resolver,
  )

  result, error = _run(handler({
    "background": False,
    "objective": "Collect page state",
  }))

  assert error is None
  assert result == succeeded_child_task_result(runner.calls[0])
  dispatcher = runner.calls[0]["dispatcher"]
  assert dispatcher._mcp_session_inject_servers == set()
  assert dispatcher._interceptors == []






def test_named_child_does_not_inherit_loaded_servers_for_session_injection() -> None:
  effective = _effective_mcp_session_inject_servers(
    admitted_mcp_scope={},
    configured_servers={"market-data-mcp"},
  )

  assert effective == set()


def test_named_child_session_injection_requires_declaration_and_scope() -> None:
  effective = _effective_mcp_session_inject_servers(
    admitted_mcp_scope={"browser": {"browser_open"}},
    configured_servers={"browser", "outside-scope", "loaded-only"},
  )
  unrestricted = _effective_mcp_session_inject_servers(
    admitted_mcp_scope={"browser": {"browser_open"}},
    configured_servers=None,
  )

  assert effective == {"browser"}
  assert unrestricted == {"browser"}


