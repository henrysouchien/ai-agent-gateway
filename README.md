# ai-agent-gateway

Deploy an AI agent as an HTTP/SSE service without rebuilding session, tool,
approval, and execution infrastructure around the model loop. Requires Python
3.10 or newer.

## Ownership

Owner doc: [`docs/architecture.md`](docs/architecture.md) — the package's architecture page (`agent_gateway/README.md` covers internal modules; detailed behavioral contracts live in [`docs/contracts.md`](docs/contracts.md)). Product wiring and approval policy belong to the embedding app (`docs/reference/AGENT_INFRASTRUCTURE.md`, `docs/reference/agent-tool-policy-architecture.md`).

This package owns the generic FastAPI chat surface, sessions and JWTs, SSE event
stream, model/tool run loop, tool dispatch, approvals, code execution, skills,
sub-agents, autonomous execution, and heartbeat support.

It does not own an embedding product's profiles, prompts, channel policy,
domain tools, research data, or business schemas (supplied through
`create_gateway_app()` or `create_agent()`). Provider adapters, credential
stores, transport types, and one-shot completions belong to
[`hank_model_transport`](../model-transport/hank_model_transport/); model
registries and selection policies belong to `hank-model-authority`
(`packages/model-authority/`).

The wheel imports without an application checkout; `server_policy` is
process-scoped. Storage-owner syntax enters once at
`user_identity_mapping.parse_storage_identity` ([details](docs/contracts.md#storage-identity-autonomous-inbox--sub-agent-continuations)).

- **`FORK`** — Forks are branches, not children: inherit parent context with empty children, derived from fork registration. Remove the `FORK_ORCHESTRATION_TOOLS` name set.
- **`INV-JOB-RESTART-2026-10-08`** — Startup recovery fails ordinary MCP orphan jobs while retaining their verified owner, without replay, and steering fails typed. A separately admitted verified-owner `claim_research_task` handoff may survive restart for `run_claimed_task` and authenticated steering; no dead-worker spoof or row-status rewrite is allowed.
- **`P6`** — Each job has one bounded mailbox for steering, questions, requests, answers and handle citations. Child-originated text is evidence.
- **`P3`** — Use one namespace of underscore-joined base36 ids, with lineage in a column and labels in a sidecar. Resumable work parks at exhausted turns or its dollar share and continues on the same transcript and bind.

## Main entrypoints

| Source | Primary symbol | Use it for |
| --- | --- | --- |
| [`agent_gateway/easy.py`](agent_gateway/easy.py) | `create_agent()` | Small server from a prompt, tools, skills, and provider configuration |
| [`agent_gateway/server.py`](agent_gateway/server.py) | `create_gateway_app()` | Product-owned runtime factories, auth, policy, and lifecycle integration |
| [`agent_gateway/gateway_server.py`](agent_gateway/gateway_server.py) | `run_gateway_server()` / `main()` | Single-worker TCP launcher, claim-signing fd adoption, and startup-failure logging |
| [`agent_gateway/autonomous.py`](agent_gateway/autonomous.py) | `run_autonomous()` / `run_autonomous_sync()` | Prebound headless one-shot with no HTTP server |
| [`agent_gateway/admission.py`](agent_gateway/admission.py) | `admit()` | Shared spawn, continuation, message, and handle authority |
| [`agent_gateway/runner.py`](agent_gateway/runner.py) | `AgentRunner` | The run loop: composes the `runner_*.py` mixins, with the turn loop in `RunnerRunLoopMixin` ([`runner_run_loop.py`](agent_gateway/runner_run_loop.py)) |
| [`agent_gateway/containment_settings.py`](agent_gateway/containment_settings.py) | `ContainmentSettings` | Live view of containment bounds over `agent_gateway/run_settings.py` (`HANK_RUN_SETTINGS_PATH`) |
| [`agent_gateway/completion_reads.py`](agent_gateway/completion_reads.py) | `read_runner_completion()` | Schema-v1 raw completion facts over runner, registry, EventLog, and session log ([details](docs/contracts.md#completion-reads-schema-version-1)) |
| [`agent_gateway/session.py`](agent_gateway/session.py) | `SessionLife`, `GatewaySession.reserve_turn()` / `attach_turn()` / `attach_turn_spending()` / `finish_turn()`, `turn_phase()`, `replayable_turn()` | Typed session life (`LIVE`/`RETIRING`/`GONE`, monotonic incarnation) and single-writer turn slot (`VACANT`/`RESERVED`/`ATTACHED`) shared across `/chat`, control-plane chat, tool door, and Continue |
| [`agent_gateway/event_log.py`](agent_gateway/event_log.py) | `UserEventBus`, `RunPhase`, `TurnRef`, `CursorAheadOfRunError` | Typed per-run event lifecycle (`OPEN`/`IDLE`/`FINAL`) with scoped chat publishes, cursor preservation across idle eviction, and 409 `cursor_ahead_of_run` on ahead cursors |
| [`agent_gateway/heartbeat.py`](agent_gateway/heartbeat.py) | `HeartbeatLoop` | Repeated prebound autonomous work with quiet windows and backoff |
| [`agent_gateway/cli.py`](agent_gateway/cli.py) | `main()` (`agent init` / `agent run` / `agent auth`) | Scaffold, run, and manage provider credentials |
| [`agent_gateway/runner_usage.py`](agent_gateway/runner_usage.py) | `apply_provider_diagnostics()` / `apply_thinking_event()` | Folds provider ids, rate-limit diagnostics, and uncapped thinking tallies into turn usage |
| [`agent_gateway/gateway_address.py`](agent_gateway/gateway_address.py) | `gateway_base_url()` | Single reader and default owner for `GATEWAY_BASE_URL` |
| [`packages/model-transport/hank_model_transport/send_prompt.py`](../model-transport/hank_model_transport/send_prompt.py) | `send_prompt()` / `send_prompt_sync()` | Prebound one-shot prompt→completion call with explicit `completion_record_root` |

Detailed behavioral contracts (continuations, final-answer checks, child environments, admission/delegation, completion reads v1, cancel/reap/takeover/pause, provider auth pools, durable base-chat history v2, and code-execution compute/host-wait accounting) live in [`docs/contracts.md`](docs/contracts.md).

## Quick start

```bash
pip install "ai-agent-gateway[anthropic]"
export ANTHROPIC_API_KEY="your-anthropic-api-key"
export USER_DATA_DIR="$PWD/.agent-data"
mkdir -p "$USER_DATA_DIR/gateway" && chmod 700 "$USER_DATA_DIR" "$USER_DATA_DIR/gateway"
agent init my-agent && cd my-agent && agent run
```

Or create a FastAPI app directly:

```python
from agent_gateway import create_agent

app = create_agent("You are a concise research assistant.", agent_type="example")
```

For provider login flows (`agent auth login <provider>`), multi-account pools, Anthropic quota selection, and `GET /api/chat/history` (schema v2), see [`docs/contracts.md`](docs/contracts.md#provider-auth-pools--anthropic-quota-selection) and [`docs/quickstart.md`](docs/quickstart.md).

## Request shape

```text
HTTP client
  -> create_agent() or create_gateway_app()
  -> ChatRuntime
  -> AgentRunner.run() (provider stream and model/tool loop)
  -> ToolDispatcher.dispatch()
       |-- local Python handler
       |-- MCP stdio server
       |-- approval policy
       |-- code execution
       `-- run_agent sub-agent
  -> EventLog -> SSE response
```

Headless calls use the same runner, tools, skills, and provider abstractions, returning `RunOutput`. Code-execution compute/host-wait bracketing and native approval custody are specified in [`docs/contracts.md`](docs/contracts.md#code-execution-computehost-wait-accounting--native-approval-custody).

## Develop and verify

Update gateway dependencies from the repository root (`docs/reference/python-environments-and-packaging.md`):

```bash
make gateway-deps-update PKG=<name>   # then: make gateway-deps-install
```

Run package tests (package-local fixtures in `gateway_test_support/`, no embedding checkout required). Standalone:

```bash
pytest --import-mode=importlib tests
```

Inside the Hank monorepo this directory run is scheduled through `testbudget request`, or name the module you changed.

Runnable examples live under [`examples/`](examples/) (`examples/07-full-production/`, `examples/09-autonomous/`).

## Documentation

- [Detailed contracts & invariants](docs/contracts.md)
- [Quickstart](docs/quickstart.md)
- [Architecture](docs/architecture.md)
- [HTTP and SSE API](docs/http-api.md)
- [Python API reference](docs/api-reference.md)
- [MCP server configuration](docs/mcp-server-catalog.md)
- [Framework comparison](docs/comparison.md)
- [Contributing](CONTRIBUTING.md)

## License

MIT
