from pathlib import Path

from agent_gateway import create_agent
from agent_gateway.admission import ToolQuestion
from agent_gateway.tool_availability import (
  AuthorityView, Placement, Posture, ProductDefaults, RegisteredTool,
  SkillDeclaration, SurfaceFacts, ToolAnswer, ToolSettings, ToolSituation, answer_tools,
)


def example_tool_answerer(question: ToolQuestion) -> ToolAnswer:
  """Example authority: allow registered local/MCP routes, bounded by the parent.

  Real applications should build AuthorityView from their session permissions.
  These examples have no host-shell or code backend authority.
  """
  tools = {name: RegisteredTool(name, "local_handler", None) for name in question.local_routes}
  for name in (tool for skill in question.skills for tool in skill.tools):
    if name.startswith("mcp__"):
      server = name.split("__", 2)[1]
      if server in question.placement_servers:
        tools[name] = RegisteredTool(name, "mcp", server)
  defaults = ProductDefaults(
    version=1, content_hash="example-routes-v1", source=__file__,
    tools=tools, base=tuple(sorted(question.local_routes)), groups={},
    agent_type_groups={question.agent_type: {}}, rules=(),
  )
  return answer_tools(
    ToolSituation(
      surface=SurfaceFacts("example", frozenset(), False),
      posture=Posture(host_shell=False, code_backend=False),
      placement=Placement(question.placement_servers, canvas_build=False),
      run_kind=question.run_kind, person_present=True, agent_type=question.agent_type,
      skills=question.skills,
      tenant=question.tenant, parent_answer=question.parent_answer,
    ),
    AuthorityView(),
    ToolSettings(defaults, question.user_rules, question.launch_rules),
  )


SKILLS_DIR = Path(__file__).parent / "skills"

app = create_agent(
  "When a task has a clear research phase or summarization phase, use run_agent with the named skills "
  "instead of doing everything in one long turn.",
  skills_dir=SKILLS_DIR,
  agent_type="example",
  tool_answerer=example_tool_answerer,
)
