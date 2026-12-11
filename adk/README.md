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

Optional extras: `openai`, `anthropic`, `ollama`, `nvidia` or `deepseek` for the model, `postgres` or `sqlite` for persistence, `telemetry`, or `all`.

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
It is deprecated and will be removed in the next release; see [docs/bat-adk.md](docs/bat-adk.md).

## Documentation

The BAT-ADK uses [`pydoc-markdown`](https://pydoc-markdown.readthedocs.io/) to generate API documentation directly from Python docstrings.

### Generating the Documentation

To build the documentation locally, run:

```bash
uv run pydoc-markdown
```

The generated documentation will be available at `adk/build/docs/content/bat-adk`
