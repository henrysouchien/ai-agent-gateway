"""The proxy set is forwarded to autonomous children (VERIFY b1046498)."""
from agent_gateway.child_environment import (
  AUTONOMOUS_CHILD_ENVIRONMENT,
  filter_child_environment,
)

def test_autonomous_child_environment_forwards_the_proxy_set():
  projected = filter_child_environment(
    {
      "HTTP_PROXY": "http://proxy.example:8080",
      "HTTPS_PROXY": "https://proxy.example:8443",
      "ALL_PROXY": "http://all.example:9000",
      "http_proxy": "http://proxy.example:8080",
      "https_proxy": "https://proxy.example:8443",
      "all_proxy": "http://all.example:9000",
    },
    purpose=AUTONOMOUS_CHILD_ENVIRONMENT,
  )
  assert projected == {
    "HTTP_PROXY": "http://proxy.example:8080",
    "HTTPS_PROXY": "https://proxy.example:8443",
    "ALL_PROXY": "http://all.example:9000",
    "http_proxy": "http://proxy.example:8080",
    "https_proxy": "https://proxy.example:8443",
    "all_proxy": "http://all.example:9000",
  }
