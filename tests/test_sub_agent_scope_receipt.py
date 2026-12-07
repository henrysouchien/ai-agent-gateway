from __future__ import annotations

import pytest

from agent_gateway.skills import (
  SkillProfile,
  compile_agent_operation,
  generic_explore_profile,
)
from agent_gateway.capability_resolution import (
  admitted_tool_routes,
  derive_dispatcher_allowlist,
  granted_tool_ids,
)
from agent_gateway.sub_agent_scope_receipt import (
  admit_operation_tools,
  dispatcher_scopes_from_admitted_routes,
  parse_tool_grant,
  reissue_tool_grant,
)
from agent_workflow_contracts import (
  AdmittedToolRoute,
  ExecutionIdentity,
  OperationUnavailable,
  ResolvedAuthority,
  ToolGrant,
  ToolGrantEntry,
  sha256_digest,
)
from agent_workflow_contracts.models import CatalogToolEffect
from gateway_test_support.host_policy import owner_session_host_policy


class _Mcp:
  def __init__(self) -> None:
    self.routes = {
      "propose_record": "records",
      "web_search": "web",
      "write_record": "records",
    }

  def is_mcp_tool(self, name: str) -> bool:
    return name in self.routes

  def get_server_for_tool(self, name: str) -> str | None:
    return self.routes.get(name)

  def get_original_tool_name(self, name: str) -> str:
    return name

  def get_policy_tool_name(self, name: str) -> str | None:
    return name if name in self.routes else None


def _operation():
  return compile_agent_operation(
    generic_explore_profile(),
  )


def _effect(
  tool_id: str,
  _server: str | None,
  _local: bool,
) -> CatalogToolEffect | None:
  if tool_id in {"file_read", "web_search"}:
    return "read"
  if tool_id == "propose_record":
    return "propose"
  if tool_id == "write_record":
    return "write"
  return None


def test_model_writer_with_artifact_only_contract_compiles_proposal_authority() -> None:
  profile = SkillProfile(
    execution_class="node.implement",
    name="artifact-model-build",
    system_prompt="Build one immutable model artifact.",
    agent_callable=True,
    mutation_mode="model_writer",
    metadata={
      "semantic_metadata": {
        "allowed_effects": ["artifact_write", "read"],
        "tool_refs": [
          {"kind": "local", "tool_id": "file_read"},
          {
            "kind": "mcp",
            "server_id": "records",
            "tool_id": "propose_record",
          },
        ],
        "capability_requirements": [
          {
            "name": "artifact.propose/v1",
            "required": True,
            "binding_modes": ["live_tool"],
          },
          {
            "name": "corpus.read/v1",
            "required": True,
            "binding_modes": ["live_tool"],
          },
        ],
      },
    },
  )
  operation = compile_agent_operation(
    profile,
  )

  assert operation.workspace_scope == "workspace_write"
  assert {
    requirement.name for requirement in operation.required_capabilities
  } == {"artifact.propose/v1", "corpus.read/v1"}
  authority = admit_operation_tools(
    operation,
    grant_id="grant:artifact-model-build",
    operation_tool_ids=("file_read", "propose_record"),
    definitions=(
      {"name": "file_read"},
      {"name": "propose_record"},
    ),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )

  assert isinstance(authority, ResolvedAuthority)
  assert granted_tool_ids(authority) == frozenset({"file_read", "propose_record"})
  assert {
    binding.capability for binding in authority.bindings
  } == {"artifact.propose/v1", "corpus.read/v1"}


def test_semantic_route_compiles_declared_tools_without_a_workspace_effect_ceiling(owner_session_host_policy) -> None:
  owner_session_host_policy.get_read_capability = lambda name, _server: (
    "web.read/v1" if name == "web_search" else None
  )
  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:task-1",
    operation_tool_ids=("file_read", "web_search", "write_record"),
    definitions=(
      {"name": "file_read"},
      {"name": "web_search"},
      {"name": "write_record"},
      {"name": "undeclared_support"},
    ),
    local_tool_handlers={"file_read": object(), "undeclared_support": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )

  assert isinstance(authority, ResolvedAuthority)
  assert granted_tool_ids(authority) == frozenset({"file_read", "web_search", "write_record"})
  assert [item.effect for item in authority.grant.tools] == ["read", "read", "write"]
  assert derive_dispatcher_allowlist(authority) == {
    "web": frozenset({"web_search"}),
    "records": frozenset({"write_record"}),
  }
  # Granular, not one coarse row: the workspace corpus and the open web are
  # separate declared domains bound to separate routes (B-8).
  assert {binding.capability for binding in authority.bindings} == {
    "corpus.read/v1",
    "web.read/v1",
  }
  assert parse_tool_grant(authority.grant) == authority.grant


def test_required_semantic_capability_fails_closed_as_a_visible_offer() -> None:
  """B-6: the Left is returned and named, never a silent drop or a raise.

  The unsatisfiable operation used to raise ``OperationToolAdmissionError``
  from inside the admission helper. It now resolves to the visible
  ``OperationUnavailable`` the ``run_agent`` boundary projects verbatim as
  ``operation_unavailable``, with the unmet capability named.
  """

  profile = SkillProfile(
    execution_class="node.explore",
    name="filings-only",
    system_prompt="Read filings.",
    agent_callable=True,
    mutation_mode="read_only",
    metadata={
      "semantic_metadata": {
        "tool_refs": [
          {
            "kind": "mcp",
            "server_id": "research-corpus-mcp",
            "tool_id": "filings_search",
          }
        ],
        "capability_requirements": [
          {
            "name": "filings.read/v1",
            "required": True,
            "binding_modes": ["live_tool"],
          }
        ],
      },
    },
  )
  # Coherent against its own ceiling; the *parent* is what cannot route it.
  operation = compile_agent_operation(profile)

  unavailable = admit_operation_tools(
    operation,
    grant_id="grant:task-2",
    operation_tool_ids=("filings_search",),
    definitions=({"name": "write_record"},),
    local_tool_handlers={},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )

  assert isinstance(unavailable, OperationUnavailable)
  assert unavailable.code == "missing_route"
  assert "no compatible admitted route" in unavailable.detail
  assert [item.capability for item in unavailable.unsatisfied] == [
    "filings.read/v1",
  ]


def test_resolved_authority_carries_the_threaded_execution_identity() -> None:
  """B-6/D-B6-1: the identity an operation executes under rides the authority."""

  identity = ExecutionIdentity(
    tenant_id="tenant-1",
    credential_handle_id="credential-1",
  )
  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:task-identity",
    operation_tool_ids=("file_read", "web_search"),
    definitions=({"name": "file_read"}, {"name": "web_search"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
    identity=identity,
  )

  assert isinstance(authority, ResolvedAuthority)
  assert authority.identity == identity


def test_caller_exclusions_are_a_resolver_input_not_a_later_subtraction() -> None:
  """D-B6-2: an excluded tool is never granted, so nothing takes it back."""

  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:task-excluded",
    operation_tool_ids=("file_read", "web_search"),
    definitions=({"name": "file_read"}, {"name": "web_search"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
    exclusions=frozenset({"file_read"}),
  )

  assert isinstance(authority, ResolvedAuthority)
  assert granted_tool_ids(authority) == frozenset({"web_search"})
  assert derive_dispatcher_allowlist(authority) == {"web": frozenset({"web_search"})}


def test_persisted_grant_parses_without_digest_reverification() -> None:
  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:task-3",
    operation_tool_ids=("file_read", "web_search"),
    definitions=({"name": "file_read"}, {"name": "web_search"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )
  assert isinstance(authority, ResolvedAuthority)
  payload = authority.grant.model_dump(mode="json")
  payload["digest"] = "sha256:" + "0" * 64

  assert parse_tool_grant(payload).tools == authority.grant.tools


def test_reissued_grant_keeps_persisted_route_scopes() -> None:
  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:task-4",
    operation_tool_ids=("file_read", "web_search"),
    definitions=({"name": "file_read"}, {"name": "web_search"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )
  assert isinstance(authority, ResolvedAuthority)
  reissued = reissue_tool_grant(
    authority.grant,
    grant_id="grant:task-4-resume",
  )

  tools, local_tools, mcp_scope = dispatcher_scopes_from_admitted_routes(
    reissued,
    admitted_tool_routes(authority),
  )

  assert tools == frozenset({"file_read", "web_search"})
  assert local_tools == frozenset({"file_read"})
  assert mcp_scope == {"web": {"web_search"}}
  assert reissued.grant_id == "grant:task-4-resume"
  assert reissued.digest != authority.grant.digest


def test_persisted_routes_project_exact_local_and_mcp_dispatcher_scopes() -> None:
  entries = (
    ToolGrantEntry(tool_id="file_read", route_id="local", effect="read"),
    ToolGrantEntry(tool_id="web_search", route_id="server-a", effect="read"),
  )
  grant_id = "grant:persisted-routes"
  grant = ToolGrant(
    grant_id=grant_id,
    tools=entries,
    digest=sha256_digest({
      "grant_id": grant_id,
      "tools": [entry.model_dump(mode="json") for entry in entries],
    }),
  )
  routes = (
    AdmittedToolRoute(tool_id="file_read", origin="local", server_id=None),
    AdmittedToolRoute(
      tool_id="web_search",
      origin="mcp",
      server_id="server-a",
    ),
  )

  all_tools, local_tools, mcp_scope = dispatcher_scopes_from_admitted_routes(
    grant,
    routes,
  )

  assert all_tools == frozenset({"file_read", "web_search"})
  assert local_tools == frozenset({"file_read"})
  assert mcp_scope == {"server-a": {"web_search"}}

  assert dispatcher_scopes_from_admitted_routes(
    grant,
    tuple(reversed(routes)),
  ) == (all_tools, local_tools, mcp_scope)


def test_admitted_route_origin_requires_its_exact_server_shape() -> None:
  with pytest.raises(ValueError, match="local admitted tool routes"):
    AdmittedToolRoute(
      tool_id="file_read",
      origin="local",
      server_id="server-a",
    )
  with pytest.raises(ValueError, match="MCP admitted tool routes require"):
    AdmittedToolRoute(
      tool_id="web_search",
      origin="mcp",
      server_id=None,
    )
  with pytest.raises(ValueError, match="at least 1 character"):
    AdmittedToolRoute(
      tool_id="web_search",
      origin="mcp",
      server_id=" ",
    )


def test_resolved_authority_projects_into_pure_persisted_route_scopes() -> None:
  authority = admit_operation_tools(
    _operation(),
    grant_id="grant:pure-route-projection",
    operation_tool_ids=("file_read", "web_search"),
    definitions=({"name": "file_read"}, {"name": "web_search"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=_effect,
  )
  assert isinstance(authority, ResolvedAuthority)

  all_tools, local_tools, mcp_scope = dispatcher_scopes_from_admitted_routes(
    authority.grant,
    admitted_tool_routes(authority),
  )

  assert all_tools == frozenset({"file_read", "web_search"})
  assert local_tools == frozenset({"file_read"})
  assert mcp_scope == {"web": {"web_search"}}


def _essential_write_profile() -> SkillProfile:
  return SkillProfile(
    execution_class="node.implement",
    name="study-runner",
    system_prompt="Run one study through its own door.",
    agent_callable=True,
    mutation_mode="model_writer",
    metadata={
      "semantic_metadata": {
        "allowed_effects": ["read", "state_write"],
        "tool_refs": [
          {"kind": "local", "tool_id": "file_read"},
          {
            "kind": "mcp",
            "server_id": "records",
            "tool_id": "propose_record",
          },
          {
            "kind": "mcp",
            "server_id": "records",
            "tool_id": "write_record",
            "essential": True,
          },
        ],
        "capability_requirements": [
          {
            "name": "corpus.read/v1",
            "required": True,
            "binding_modes": ["live_tool"],
          },
          {
            "name": "state.mutate/v1",
            "required": True,
            "binding_modes": ["live_tool"],
          },
        ],
      },
    },
  )


def test_a_declared_essential_route_is_required_at_admission() -> None:
  """A sibling write serves state.mutate/v1; the operation's own door is a route."""

  operation = compile_agent_operation(_essential_write_profile())
  assert operation.essential_routes == ("mcp__records__write_record",)

  def admit(held: tuple[str, ...]):
    return admit_operation_tools(
      operation,
      grant_id="grant:study-runner",
      operation_tool_ids=held,
      definitions=tuple({"name": name} for name in held),
      local_tool_handlers={"file_read": object()},
      mcp_client=_Mcp(),
      effect_resolver=lambda tool_id, server, local: (
        "write" if tool_id in {"write_record", "propose_record"}
        else _effect(tool_id, server, local)
      ),
      exposed_route_ids={"mcp__records__write_record": "write_record"},
    )

  held_without_door = admit(("file_read", "propose_record"))
  with_door = admit(("file_read", "propose_record", "write_record"))

  assert isinstance(held_without_door, OperationUnavailable)
  assert held_without_door.missing_routes == ("write_record",)
  assert isinstance(with_door, ResolvedAuthority)
  assert "write_record" in granted_tool_ids(with_door)


def test_essential_route_ids_follow_the_callers_exposed_names() -> None:
  """Canonical ``mcp__server__tool`` declarations meet exposed dispatcher names."""

  operation = compile_agent_operation(_essential_write_profile())

  authority = admit_operation_tools(
    operation,
    grant_id="grant:study-runner-exposed",
    operation_tool_ids=("file_read", "write_record"),
    definitions=({"name": "file_read"}, {"name": "write_record"}),
    local_tool_handlers={"file_read": object()},
    mcp_client=_Mcp(),
    effect_resolver=lambda tool_id, server, local: (
      "write" if tool_id == "write_record" else _effect(tool_id, server, local)
    ),
    exposed_route_ids={"mcp__records__write_record": "write_record"},
  )

  assert isinstance(authority, ResolvedAuthority)
  assert granted_tool_ids(authority) == frozenset({"file_read", "write_record"})


@pytest.mark.parametrize(
  ("effect", "granted"),
  [("portfolio_config", True), ("irreversible", False)],
)
def test_child_grants_portfolio_configuration_but_not_money_tools(
  owner_session_host_policy, effect, granted,
) -> None:
  owner_session_host_policy.get_tool_class = lambda _server, _tool: effect
  operation = _operation().model_copy(update={"required_capabilities": ()})
  authority = admit_operation_tools(
    operation,
    grant_id="grant:portfolio",
    operation_tool_ids=("write_record",),
    definitions=({"name": "write_record"},),
    local_tool_handlers={},
    mcp_client=_Mcp(),
  )

  assert isinstance(authority, ResolvedAuthority)
  assert ("write_record" in granted_tool_ids(authority)) is granted
  if granted:
    assert authority.grant.tools[0].effect == "write"
