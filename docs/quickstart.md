# Quickstart

This gets you from `pip install` to a streaming agent response in about five minutes.

`create_agent()` uses the `session.driver` default from the packaged model
registry. Anthropic, Codex, OpenAI, and XAI are built in; pass a stable
`model_key` when you need a non-default choice. Move to `create_gateway_app()`
when you need custom runtime assembly.

## 1. Install

```bash
pip install "ai-agent-gateway[anthropic]"
```

OpenAI variant:

```bash
pip install "ai-agent-gateway[openai]"
```

## 2. Set Your Provider Credential

```bash
export ANTHROPIC_API_KEY="your-anthropic-api-key"
```

If you prefer OAuth-style auth, `create_agent()` also supports `ANTHROPIC_AUTH_TOKEN`.

For OpenAI:

```bash
export OPENAI_API_KEY="your-openai-api-key"
```

The gateway's approval ledger needs an absolute, private state directory. For
local development:

```bash
export USER_DATA_DIR="$PWD/.agent-data"
mkdir -p "$USER_DATA_DIR/gateway"
chmod 700 "$USER_DATA_DIR" "$USER_DATA_DIR/gateway"
```

Keep `USER_DATA_DIR` stable across restarts. In production, also set a stable,
deployment-specific `GATEWAY_AUDIT_HMAC_SECRET` rather than relying on the
development fallback.

## 3. Create an Agent Project

```bash
agent init my-agent
cd my-agent
```

This creates `agent.yaml`, `agent.py`, `README.md`, and an `outputs/`
directory. The default project runs on `127.0.0.1:8000` with API routes under
`/api`; it does not enable skills. To enable them, configure `skills_dir`,
`agent_type`, and `tool_answerer: module:callable`, naming your application's
zero-argument tool-answerer factory. `agent run` loads that declared factory.

## 4. Run It

```bash
agent run
```

The server is now listening on `http://127.0.0.1:8000`.

## Manual Python Variant

You can still build the project by hand if you prefer direct Python files.

Create `agent.py`:

Save this as `agent.py`:

```python
from agent_gateway import create_agent

app = create_agent(
  "You are a concise assistant. Answer clearly and use short paragraphs."
)
```

To use OpenAI instead:

```python
from agent_gateway import create_agent

app = create_agent(
  "You are a concise assistant. Answer clearly and use short paragraphs.",
  provider="openai",
  model_key="openai.gpt-6-1-sol",
)
```

That is enough to start a working gateway. By default:

- the HTTP API is mounted under `/api`
- session init accepts any non-empty API key unless you configure `valid_api_keys`
- the server streams responses over SSE

Run it with uvicorn:

```bash
uvicorn agent:app --reload --port 8000
```

The server is now listening on `http://127.0.0.1:8000`.

## 5. Initialize a Session

The chat API is session-based. First, exchange an API key for a JWT session token.

```bash
curl -s http://127.0.0.1:8000/api/chat/init \
  -H 'Content-Type: application/json' \
  -d '{"api_key":"local-demo-key","user_id":"demo-user"}'
```

Example response:

```json
{
  "user_id": "demo-user",
  "session_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "session_id": "sess_1234abcd...",
  "expires_at": 1770000000,
  "schema_version": 1,
  "capability_choices": {
    "plan.author": {},
    "session.driver": {}
  }
}
```

The capability entries are abbreviated here; each includes revisions,
selection notices, and authenticated stable-key choices. See the
[HTTP API](./http-api.md) for the full shape.

Capture the token for the next step:

```bash
SESSION_TOKEN=$(curl -s http://127.0.0.1:8000/api/chat/init \
  -H 'Content-Type: application/json' \
  -d '{"api_key":"local-demo-key","user_id":"demo-user"}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_token"])')
```

## 6. Send a Chat Request

Use the session token as a bearer token and post to `/api/chat`. Keep `-N` so `curl` prints the SSE stream as it arrives.

```bash
curl -N http://127.0.0.1:8000/api/chat \
  -H "Authorization: Bearer $SESSION_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "user_id": "demo-user",
    "messages": [
      {"role": "user", "content": "Explain in two sentences what this package does."}
    ],
    "context": {"channel": "web"}
  }'
```

## 7. Watch the Response Stream

You will see SSE events like this:

```text
data: {"seq":1,"session_id":"sess_1234abcd...","schema_version":1,"event":{"type":"text_delta","text":"This package turns an agent into an HTTP service with sessions, streaming, and tool dispatch built in. "}}

data: {"seq":2,"session_id":"sess_1234abcd...","schema_version":1,"event":{"type":"text_delta","text":"It lets you start simple with a prompt and then add MCP tools, local tools, skills, approvals, and code execution."}}

data: {"seq":3,"session_id":"sess_1234abcd...","schema_version":1,"event":{"type":"stream_complete","usage":{"input_tokens":123,"output_tokens":45,"estimated_cost":0.0012}}}
```

Every SSE `data:` value is an envelope. Read the event type and payload from
its `event` member; use `seq` for resumption and de-duplication.

The most important client-visible event types are:

- `text_delta`
- `thinking_delta`
- `tool_call_start`
- `tool_call_complete`
- `tool_approval_request`
- `tool_output_chunk`
- `stream_complete`
- `error`

Full event and endpoint details: [HTTP API](./http-api.md)

## 8. Next Steps

- Add MCP tools: see [`../examples/02-mcp-tools/`](../examples/02-mcp-tools/)
- Add local Python tools: see [`../examples/03-local-tools/`](../examples/03-local-tools/)
- Add code execution: see [`../examples/04-code-execution/`](../examples/04-code-execution/)
- Add skills and sub-agents: see [`../examples/05-skills/`](../examples/05-skills/)
- Run headless (cron/batch): see [`../examples/09-autonomous/`](../examples/09-autonomous/)
- Start from complete `agent.yaml` projects: see [`../examples/10-daily-briefing/`](../examples/10-daily-briefing/) and [`../examples/11-research-report/`](../examples/11-research-report/)
- Move to `create_gateway_app()`: see [Architecture](./architecture.md) and [API Reference](./api-reference.md)

## Troubleshooting

### The agent refuses to start without a bound credential

Live `create_agent()` sessions fail closed when no provider credential can be
bound. Configure the credential before starting the session; test-only stub
responses require explicit low-level runner opt-in and are not part of the Easy
API.

### My MCP server will not start

If you use an `npx`-based MCP server, install Node.js first and verify the command works outside the gateway.

### Code execution does not use Docker

That is expected unless the gateway is configured for Docker. The session runs one kernel, placed by `CodeExecutionConfig.placement`: `"local"` (the default) runs it on the host, and `"docker"` runs the same kernel in a container built from `docker_image`. There is no fallback between placements; if you configured `"docker"` and Docker or the image is unavailable, the cell returns a `backend_unavailable` error instead of running on the host. `docker_backend_unavailable_reason(config)` returns the reason (e.g. `No such image`).

### Session init fails with 401

If you configured `valid_api_keys`, `/api/chat/init` will reject any API key not in that allowlist.

### Startup says `approval database requires USER_DATA_DIR`

Set the absolute local state directory and create its private `gateway/`
subdirectory as shown in step 2. The gateway intentionally does not create or
weaken permissions on that trusted parent directory.
