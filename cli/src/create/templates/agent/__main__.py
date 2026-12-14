import asyncio

import bat
from dotenv import load_dotenv

from src.graph import build_graph


async def main() -> None:
    # First: config.yaml's ${VAR} and the API keys may come from .env.
    load_dotenv()
    config = bat.load_agent_config()
    card = bat.load_agent_card(config.agent_card)
    bat.init_telemetry(
        config,
        service_name=card.name,
        privacy_floor="__TELEMETRY_PRIVACY_FLOOR__",
    )
    checkpointer = await bat.init_checkpointer(config.persistence)
    graph = await build_graph(config, checkpointer)
    server = bat.BATAgentServer(
        card, config, bat.BATAgentExecutor(graph, card.name)
    )
    # Healthchecks poll /ping.
    server.app.add_route("/ping", bat.ping_route, methods=["GET"])
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
