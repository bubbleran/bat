# BubbleRAN Agentic Toolkit - Agent Development Kit (ADK)

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../LICENSE)
[![PyPI version](https://img.shields.io/pypi/v/bat-adk)](https://pypi.org/project/bat-adk/)

The **BAT-ADK** is a Python-based Software Development Kit designed to simplify the development, deployment, and integration of AI Agents within the BubbleRAN architecture.
This repository includes the ADK framework ([BubbleRAN Software License](https://bubbleran.com/resources/files/BubbleRAN_Licence-Agreement-1.3.pdf)).

## Key Features
- 🛠️ Small `bat.*` building blocks (config, model, MCP tools, remote agents, persistence, telemetry), each returning a native LangChain/LangGraph object
- 🔗 Serves your own [LangGraph](https://pypi.org/project/langgraph/) graph over [A2A](https://pypi.org/project/a2a-sdk/), with tools from [MCP](https://pypi.org/project/mcp/) servers
- 💾 Conversations kept in memory, SQLite or Postgres
- ☁️ Ready for Cloud-Native deployment with BubbleRAN [MX-AI](https://bubbleran.com/products/mx-ai/)

## Getting Started

### Prerequisites
- Python 3.12+
- `uv` (recommended) or `pip`

## Installation

### Using `uv`
```bash
uv add bat-adk
```

### Using `pip`
```bash
pip install bat-adk
```

Optional extras: `openai`, `anthropic`, `ollama`, `nvidia`, `deepseek` or `meta` for the model, `postgres` or `sqlite` for persistence, `telemetry`, or `all`.

## A Minimal Agent

```python
import asyncio
import bat
from graph import build_graph  # yours: returns a compiled graph


async def main():
    config = bat.load_agent_config()
    card = bat.load_agent_card(config.agent_card)
    bat.init_telemetry(config, service_name=card.name)
    checkpointer = await bat.init_checkpointer(config.persistence)
    graph = await build_graph(config, checkpointer)
    executor = bat.BATAgentExecutor(graph, card.name)
    server = bat.BATAgentServer(card, config, executor)
    server.app.add_route("/ping", bat.ping_route, methods=["GET"])
    await server.serve()


asyncio.run(main())
```

## Previous API

The previous API lives in `bat.v1` (`bat.v1.agent`, `bat.v1.prebuilt`, `bat.v1.chat_model_client`, `bat.v1.interop`, `bat.v1.logging`; `bat.telemetry` serves both APIs). Its old paths (`bat.agent`, `bat.prebuilt`, …) still import it with a `FutureWarning`, so an agent written for 2026.10 runs unchanged.
It is deprecated and will be removed in the next release; see [docs/bat-adk-v1.md](docs/bat-adk-v1.md).

## Documentation

The BAT-ADK uses [`pydoc-markdown`](https://pydoc-markdown.readthedocs.io/) to generate API documentation directly from Python docstrings.

### Generating the Documentation

To build the documentation locally, run:

```bash
uv run pydoc-markdown
```

The generated documentation will be available at `adk/build/docs/content/bat-adk`

## Migrating from the Previous API

An agent written for 2026.10 keeps running until the next release. To move it to the new API, replace each piece as below; [A Minimal Agent](#a-minimal-agent) shows the result.

| Previous API | New API |
|---|---|
| `AgentApplication(AgentGraphType=..., AgentStateType=..., telemetry_privacy_floor=...).run()` | `bat.load_agent_config()`, `bat.load_agent_card()`, `bat.init_telemetry(config, service_name=card.name, privacy_floor=...)`, `bat.BATAgentExecutor(graph, card.name)`, `bat.BATAgentServer(card, config, executor)` |
| `AgentConfig` | `bat.load_agent_config()`, which returns a `bat.BATAgentConfig` |
| An `AgentGraph` subclass and its `setup()` | A LangGraph graph: `StateGraph(...)`, then `.compile(checkpointer=checkpointer)` |
| `AgentState` with `from_query()` and `to_task_result()` | `bat.BATAgentState`, or any state with `messages` and `add_messages`: the user's text arrives as a `HumanMessage`, request data in `data_in` |
| `AgentTaskResult` and `AgentTaskStatus` | The final `AIMessage` is the answer and `data_out` goes back as data; to ask the user, `interrupt("question")` returns the reply's text |
| `ChatModelClient` and `ChatModelClientConfig` | `bat.init_model(config.model)`, a LangChain chat model |
| `ReActLoop` | `langchain.agents.create_agent(model, tools, checkpointer=checkpointer)` |
| `CallAgentNode` | `bat.init_a2a_clients(config.remote_agents)`: `await client.send_request(...)` in a node, or `await client.as_tool()` for the model |
| `AgentConfig.get_tools(names)` | `client = await bat.init_mcp_clients(config.mcp_servers)`, then `await bat.list_mcp_tools(client, *names)` |
| `create_logger(__name__, ...)` | `logging.getLogger(__name__)`; the application sets up logging |
| `NATConnector` | Nothing: NAT runs a compiled messages graph as is |
| `MockReActLoop`, `MockCallAgentNode` | LangChain's fake chat models, such as `GenericFakeChatModel` |
| `bat.telemetry` | Unchanged |

`config.yaml` keeps its format, with these differences:

- `checkpoints` is ignored: conversations stay in memory. To keep them across restarts, set `persistence.sqlite.file` or `persistence.postgres.url` and pass `await bat.init_checkpointer(config.persistence)` to the graph.
- `required` and `protocol` are ignored: every MCP server and remote agent must answer at startup.
- `${VAR}` is replaced in values, and an unset `VAR` is an error.
- The ADK does not load `.env`: the launcher passes it (`make`, `docker run --env-file .env`, `uv run --env-file .env .`).
