# High Level documentation of BAT-ADK

## Introduction

**BAT-ADK (BubbleRAN Agent Development Kit)** is a Python SDK built on top of [LangGraph](https://www.langchain.com/langgraph) that helps you build intelligent AI agents with minimal effort. It natively supports two standard protocols:

- **A2A (Agent-to-Agent)**: for JSONRPC 2.0 communication between agents (A2A version >= 1.0)
- **MCP (Model Context Protocol)**: for accessing external tools, prompts, and contextual data

### Protocols at a Glance

- [A2A](https://a2a-protocol.org/latest/) is the protocol for agent-to-agent communication.
- [MCP](https://modelcontextprotocol.io/docs/getting-started/intro) is used by agents to securely interact with external resources such as tools and prompts.

### Design Philosophy

BAT-ADK is designed to let you focus on **agent behavior and workflows**, not protocol details.
You define your agent's logic as a plain **LangGraph** graph, while small `bat.*` building blocks read the configuration, open the connections and serve the graph over A2A. Each building block returns a native LangChain or LangGraph object, so nothing hides your graph.

The [README](../README.md#a-minimal-agent) shows a minimal agent that uses them.

## Preliminary Concepts

Before using **BAT-ADK**, you should be familiar with a few core ideas:

- **LangGraph basics**
  Understand how to define a graph, manage graph state, use streaming, and use `interrupt()` for **Human-in-the-Loop (HITL)** interactions.

- **A2A fundamentals**
  Know the basics of the **A2A protocol**, especially what an **Agent Card**, a **task** and a **context** are.

- **MCP fundamentals**
  Have a basic understanding of the **Model Context Protocol (MCP)** and how it enables agents to access tools, prompts, and context.

## Agent Server

The **Agent Server** serves an agent built with **BAT-ADK**. It is an instance of the `BATAgentServer` class and requires three parameters:

1. **Agent Card** – loaded with `bat.load_agent_card()`
2. **Agent Configuration** – loaded with `bat.load_agent_config()`
3. **Agent Executor** – a `BATAgentExecutor` running your graph

### What Happens on Instantiation

When you create a `BATAgentServer`, it automatically:

- Adds the Agent Card's `supportedInterfaces` from `config.yaml`'s `endpoint` section (`url` and `port`)
  - `bat.load_agent_card()` reads the card from `./agent.json` or the path in `AGENT_CARD_PATH`, and expects `supportedInterfaces` to be empty
- Sets up the Request Handler, the **Task Store** (in the persistence database, or in memory) and a **Starlette** web application

### Running the Agent Server

- Call `await server.serve()` to start the **A2A Server** in the running event loop, the one that opened the checkpointer.
- Call `server.run()` to start it in a new event loop, for graphs that opened nothing elsewhere.
- Add a liveness route with `server.app.add_route("/ping", bat.ping_route, methods=["GET"])`.

On shutdown, the server closes the graph's checkpointer and the Task Store.

### Ports

- **A2A:** 9900 (default)

You can override it in `config.yaml` via `endpoint.port`.

## Agent Configuration

The **Agent Configuration** (`BATAgentConfig`) describes what an agent needs, including:

- The **endpoint** (URL and port) the agent binds to
- The **model** (provider, name, base URL) — see [Chat Model](#chat-model)
- Where conversations are kept — see [Persistence](#persistence)
- **Telemetry** (OpenTelemetry) settings — see [Telemetry](#telemetry)
- Which **MCP Servers** and other **Agents** it needs to communicate with

### Loading and Validation

- Loaded with `bat.load_agent_config()` from `config.yaml` or the path set in the `CONFIG_PATH` environment variable
- Loading only reads the file: the `bat.init_*` functions open the connections, and stop the agent if an MCP Server or Agent does not answer
- Unknown keys are errors, so a typo fails at startup
  - Keys of the previous API (`checkpoints`, `required`, `protocol`) are ignored with a warning
- `${VAR}` in a value is replaced from the environment; an unset `VAR` is an error
- `.env` is not loaded: the launcher passes it (`make`, `docker run --env-file .env`, `uv run --env-file .env .`)

**Example:**

```yaml
endpoint:
  url: http://localhost
  port: 9900

model:
  provider: openai # anthropic | deepseek | meta | nvidia | ollama | openai
  name: gpt-4.1

persistence:
  postgres:
    url: postgresql://agent:${PG_PASSWORD}@db/agents

mcp-servers:
  - name: tools
    url: http://localhost:8000/mcp

remote-agents:
  - name: SMO Agent
    url: http://localhost:10001
```

## Agent Executor

The **Agent Executor** (`BATAgentExecutor`) runs your graph for each A2A request and publishes its events.

### Key Functions

- **Execute a request**
  - Turns the request into the graph's input: the user's text as a `HumanMessage`, the first data part in `data_in`. A state without `data_in` gets every data part appended to the text as JSON.
  - Streams the graph, forwarding as progress what its nodes write with LangGraph's `get_stream_writer()`.
  - Answers with the final `AIMessage` created in this request, and `data_out` as a data part. A graph that ends without one fails the task.
  - Runs the requests of one **context** one at a time: the context is the graph's thread, so they continue the same conversation.
  - When telemetry is enabled, wraps each request in a root OpenTelemetry span (`invoke_agent`) — see [Telemetry](#telemetry).

- **Ask for input** — see [Human-in-the-Loop](#human-in-the-loop)

- **Cancel a request**
  - Currently **not implemented**

An error fails the task with only the exception's type, since its text may hold secrets.

## Agent Graph

The **Agent Graph** defines the core logic of an agent as a plain **LangGraph** graph.

### Creating a Graph

- Build it with `StateGraph`, or with a prebuilt such as `langchain.agents.create_agent`
- Compile it with the checkpointer from `bat.init_checkpointer()` — see [Persistence](#persistence)
- Give its state a `messages` field with stable message IDs — see [Agent State](#agent-state)
- Pass it to `BATAgentExecutor(graph, card.name)`

There is nothing to extend: the graph you compile is the graph that runs.

## Agent State

Each **Agent Graph** has a **State**. `BATAgentState` is a **Pydantic model** you can use as it is or extend.

### Implementing a Custom State

`BATAgentState` provides:

- `messages` – the conversation, merged by message ID through `add_messages`
- `data_in` – the request's data
- `data_out` – the data sent back next to the answer

Extend it with the fields your agent needs. `MessagesState`, or any state whose `messages` field uses `add_messages`, works too.

### How State Works

- Each request adds the user's message and resets `data_in` and `data_out`
- Each node receives the current state and returns its updates, as in any LangGraph graph
- The **Agent Executor** builds the answer from the final `AIMessage` and `data_out`

## Human-in-the-Loop

A node asks the user for input with LangGraph's `interrupt()`.

### How It Works

- `interrupt("question")` puts the task in `INPUT_REQUIRED` with the question: text for a string, a data part for anything else
- The user replies with a message carrying the **same task id**, and `interrupt()` returns the **reply's text**
  - Answers are always text: a graph that needs a number or a choice converts it
  - A data part in the reply is ordinary request data and goes to `data_in`
- While a question waits, a message from another task in the same context, or an empty reply, is rejected and the task keeps waiting
- `interrupt(question, response_schema=...)` adds an optional JSON schema of the expected answer to the question's metadata, for clients that render it

## Chat Model

`bat.init_model(config.model)` returns a LangChain **BaseChatModel** for `config.yaml`'s `model` section.

### What It Does

- Creates the model through LangChain's `init_chat_model`
- Uses OpenAI's own endpoint (no `base_url`) through the Responses API
- Passes `reasoning_effort` to Anthropic and OpenAI (to Ollama as `reasoning`) and `service_tier` to OpenAI; other providers ignore them with a warning

Token usage (input/output/total tokens) and LLM timing are captured through **OpenTelemetry** — see [Telemetry](#telemetry).

### Configuration

- **Providers:** `anthropic`, `deepseek`, `meta`, `nvidia`, `ollama` and `openai`, each with its extra (`bat-adk[openai]`, …)
- The `MODEL`, `MODEL_PROVIDER` and `BASE_URL` environment variables override the `model` section
  - `MODEL` may start with the provider, as in `ollama:qwen3:8b`
- A missing provider or name is an error

## Persistence

`await bat.init_checkpointer(config.persistence)` returns the **checkpointer** your graph keeps its conversations in. Call it in the event loop that serves the agent: its connections are bound to it.

### Options

- **Memory** (default) – conversations are lost on restart
- **SQLite** (`persistence.sqlite.file`, needs `bat-adk[sqlite]`) – a single replica, since replicas cannot share the file
- **Postgres** (`persistence.postgres.url` and optional `schema_name`, needs `bat-adk[postgres]`) – shared by every replica

The **Agent Server** keeps the A2A tasks in the same database, so a paused question survives a restart. With `schema_name`, `init_checkpointer` creates the schema and both use it.

## MCP Tools

`await bat.init_mcp_clients(config.mcp_servers)` returns one LangChain MCP client for all the **MCP Servers** in `config.yaml`.

### How to Use It

- A server that does not answer raises `ConnectionError`, so the agent does not start
- `await bat.list_mcp_tools(client)` returns the **Tools** of every server; `await bat.list_mcp_tools(client, "tools")` only those of the named ones
- A server that fails at that point is skipped with a warning

## Remote Agents

`await bat.init_a2a_clients(config.remote_agents)` returns a `RemoteAgentClient` for each **Agent** in `config.yaml`, by name.

### How to Use It

- `await client.as_tool()` turns the agent into a LangChain **Tool** for the model, described from its card's skills
- `await client.send_request(...)` calls it from a node and returns its status (`COMPLETED`, `INPUT_REQUIRED` or `FAILED`), text and data
- An agent whose card cannot be fetched raises `ConnectionError`, so the agent does not start; a failed call returns `FAILED` instead of raising

### Inside a Graph

- Calls from one conversation share the remote's A2A context, so the remote keeps the conversation too
- A question from the remote pauses your graph with `interrupt()`; your user's answer goes back to the remote as text, so it works with any A2A agent
- With a checkpointer, an exchange that already completed is not sent again when the graph resumes
- The remote's progress reaches your graph's stream

Outside a graph, `send_request` returns `INPUT_REQUIRED` to you: answer with `await client.send_request("yes", response.session)`.

When telemetry is enabled, the client passes the trace context to the remote agent so its spans join the **same trace** — see [Telemetry](#telemetry).

## Telemetry

**BAT-ADK** exports its internals as **OpenTelemetry** spans: token usage, tool calls, LLM timing and the shape of the graph. An agent calling another passes the trace context in the A2A message, so **both agents' spans land in the same trace** despite running as separate processes.

It lives behind an extra, so an agent that does not want it does not pay for it:

```toml
dependencies = ["bat-adk[telemetry]"]   # or bat-adk[all]
```

### Turning It On

Call `bat.init_telemetry(config, service_name=card.name)`; everything else is configured in `config.yaml`, under `telemetry`. **Telemetry is on as soon as `output` has at least one entry**, and spans fan out to _every_ entry, so a run can go to a collector and a file at once. Without the extra, telemetry stays off with an error in the log and the agent keeps running.

```yaml
telemetry:
  # service_name: my-agent    # optional; defaults to the service_name passed in code
  # project_name: my-agent    # optional; Phoenix project (default: "default")
  privacy: none # none | content | names | full
  output:
    - type: remote
      endpoint: http://localhost:6006
    - type: local
      file_path: spans.jsonl
```

| `type`    | Destination                                                                             |
| --------- | --------------------------------------------------------------------------------------- |
| `remote`  | OTLP/HTTP collector, e.g. Arize Phoenix. `endpoint` defaults to `http://localhost:6006` |
| `local`   | JSON Lines file, one span per line. `file_path` defaults to `spans.jsonl`               |
| `console` | stdout, for debugging                                                                   |

An unknown `type` is a validation error.

`project_name` is distinct from `service_name`: the first is the project the trace is filed under, the second labels the spans within it. **Agents that share a distributed trace must use the same `project_name`**, or the trace fragments across projects.

### Privacy

By default a span carries prompts, completions and tool definitions in full. `telemetry.privacy` decides how much of that may leave the process. It is a single ordered dial, and each level redacts everything the level below it does:

| Level     | Redacts                                                                                                                                                                                                             |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `none`    | nothing — the default                                                                                                                                                                                               |
| `content` | prompts, messages, completions, invocation parameters, every tool's description, parameter schema and call arguments, what one agent asked another and its answer (`input.value` / `output.value`), and error text. |
| `names`   | also span names, so graph node names stop leaking; span kinds (`LLM`, `CHAIN`, `TOOL`) replace them.                                                                                                                |
| `full`    | also tool names.                                                                                                                                                                                                    |

Redacted values are replaced with `__BLOCKED__` before any exporter sees them; they never leave the process.

**Token counts, span kinds, hierarchy and timing survive at every level**, so cost accounting keeps working even at `full`. What `full` costs you is anything that reconstructs tool calls from spans: those metrics key off the tool name and go empty. Use it when the tool inventory itself is considered proprietary.

The level is written as its name (`content`) or its ordinal (`1`). An unknown value is a **validation error**, not a silent fallback to `none`: a typo must not export in the clear precisely when someone was trying to lock the agent down.

### Privacy Floor

`config.yaml` sits beside the running agent and can be replaced there — a mounted ConfigMap, a swapped file, or `CONFIG_PATH` pointing elsewhere. On its own it is a default, not a guarantee.

An agent shipped as a packaged binary can set a **floor** in its own source, which is frozen into the binary along with the rest of the agent code:

```python
bat.init_telemetry(config, service_name=card.name, privacy_floor="content")
```

The effective level is the **higher** of the two, so a replaced `config.yaml` can raise privacy but never lower it. The default floor is `none`, which leaves `config.yaml` to decide alone.

### What Gets Instrumented

- **LangChain / LangGraph** — automatically, through OpenInference: token counts, prompts, completions and tool calls.
- **Agent Executor** — one root `invoke_agent <AgentName>` span per request, carrying the conversation and task ids, continuing an incoming trace when there is one.
- **Remote Agent Client** — a `CLIENT` span around each remote call, passing the trace context in the outgoing message. It also records what only the caller sees: the request (`input.value`), the answer (`output.value`) and the remote task's final state; a failed call marks the span as an error.

## Logging

BAT-ADK logs under the `bat` logger (`bat.executor`, `bat.config`, …) and configures no handler, format or level: the application does, for example with `logging.basicConfig(level=logging.INFO)`.

## Previous API

The previous API (`AgentApplication`, `AgentGraph`, `ChatModelClient`, …) is deprecated and will be removed in the next release. It is documented in [bat-adk-v1.md](bat-adk-v1.md), and the [README](../README.md#migrating-from-the-previous-api) shows how to migrate.
