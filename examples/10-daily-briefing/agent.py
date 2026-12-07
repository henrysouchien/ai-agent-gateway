from pathlib import Path

from agent_gateway.project import create_agent_from_yaml

app = create_agent_from_yaml(Path(__file__).with_name("agent.yaml"))
