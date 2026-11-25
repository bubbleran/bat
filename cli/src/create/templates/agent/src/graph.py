import bat
from langchain.agents import create_agent

SYSTEM_PROMPT = "TODO: say what this agent does and how it answers."


async def build_graph(config: bat.BATAgentConfig, checkpointer):
    """The model of config.yaml, with the tools of its mcp-servers and
    remote-agents; each one listed there must answer at startup."""
    mcp = await bat.init_mcp_clients(config.mcp_servers)
    tools = await bat.list_mcp_tools(mcp)
    agents = await bat.init_a2a_clients(config.remote_agents)
    for agent in agents.values():
        tools.append(await agent.as_tool())
    return create_agent(
        bat.init_model(config.model),
        tools,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
