import asyncio
import os
from typing import Dict, List, Literal, Optional
from urllib.parse import urlsplit, urlunsplit

import yaml
from a2a.client import A2ACardResolver
from a2a.types import AgentCard
from httpx import AsyncClient
from langchain.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import (
    StreamableHttpConnection as MCPConnection,
)
from pydantic import BaseModel, Field, field_validator, model_validator
from typing_extensions import Self, deprecated

from ...logging import create_logger
from ...telemetry.privacy import TelemetryPrivacy, parse_privacy

logger = create_logger(__name__, "debug")

DEFAULT_TIMEOUT = 60


class MCPServerConfig(BaseModel):
    """Configuration for an MCP server connection.

    Attributes:
        name (str): The name of the MCP server.
        url (str): The URL of the MCP server.
        required (bool): Whether the MCP server is required to be reachable.
            Defaults to True.
            When set to False, connection failures will be treated as if the
            server is available but always returns empty responses
            (e.g., no tools).
        timeout (int): The timeout in seconds for connecting to the MCP server.
            Defaults to 60.

    Note: the `required` attribute is not well supported yet.
    """

    name: str
    url: str
    required: bool = True
    timeout: int = DEFAULT_TIMEOUT


class RemoteAgentConfig(BaseModel):
    """Configuration for a remote A2A agent connection.

    Attributes:
        name (str): The name of the remote agent.
        url (str): The URL of the remote agent.
        required (bool): Whether the remote agent is required to be reachable.
            Defaults to True.
            When set to False, connection failures will be treated by ignoring
            the agent, i.e. no `AgentCard` will be returned.
        timeout (int): The timeout in seconds for connecting to the remote
            agent. Defaults to 60.

    Note: the `required` attribute is not well supported yet.
    """

    name: str
    url: str
    required: bool = True
    timeout: int = DEFAULT_TIMEOUT


class A2AConnection(BaseModel):
    url: str
    timeout: int


class EndpointConfig(BaseModel):
    """Where the agent is served (base URL and port).

    Read directly by ``AgentApplication`` (not via environment variables).

    A port embedded directly in ``url`` (e.g. ``http://host:8080``) is lifted
    out into ``port`` so a single value is authoritative for both binding the
    server and advertising the agent card. Specifying the port in both places
    is allowed only if they agree; a mismatch is a configuration error.

    Attributes:
        url (Optional[str]): Base URL the agent is hosted at (used to build the
            agent card interface URL). Stored without a port.
        port (Optional[int]): A2A server port. Defaults to 9900.
    """

    url: Optional[str] = None
    port: Optional[int] = None

    @model_validator(mode="after")
    def _split_port_from_url(self) -> Self:
        """Move a port embedded in ``url`` into the ``port`` field.

        Ensures the port is defined in exactly one canonical place, so the
        uvicorn bind port and the advertised agent-card URL cannot disagree.

        Raises:
            ValueError: If ``url`` carries a port that conflicts with an
                explicitly set ``port``.
        """
        if self.url is None:
            return self
        # urlsplit needs a scheme to recognise the ``host:port`` authority.
        raw = self.url if "://" in self.url else f"http://{self.url}"
        parts = urlsplit(raw)
        if parts.port is not None:
            if self.port is not None and self.port != parts.port:
                raise ValueError(
                    f"Conflicting ports: url has ':{parts.port}' but "
                    f"endpoint.port is {self.port}. Set the port in only "
                    "one place."
                )
            self.port = parts.port
            netloc = parts.hostname or ""
            self.url = urlunsplit(
                (
                    parts.scheme,
                    netloc,
                    parts.path,
                    parts.query,
                    parts.fragment,
                )
            ).rstrip("/")
        return self


class ModelConfig(BaseModel):
    """Chat model selection.

    Only ``provider``, ``name`` and ``base_url`` may be overridden by an
    environment variable: ``MODEL`` / ``MODEL_PROVIDER`` / ``BASE_URL`` take
    precedence when set (see
    :meth:`bat.v1.chat_model_client.ChatModelClientConfig.load`).

    Attributes:
        provider (Optional[str]): Model provider, e.g. ``openai``.
        name (Optional[str]): Model name, e.g. ``gpt-4.1-mini``.
        base_url (Optional[str]): Optional base URL for the provider; needed by
            local providers such as ollama.
        reasoning_effort (Optional[str]): How much the model reasons before
            answering, e.g. ``low``. Values depend on the provider.
        service_tier (Optional[str]): Processing tier for the requests, e.g.
            ``flex``. Values depend on the provider.
    """

    provider: Optional[str] = None
    name: Optional[str] = None
    base_url: Optional[str] = None
    reasoning_effort: Optional[str] = None
    service_tier: Optional[str] = None


class OutputConfig(BaseModel):
    """A single telemetry export destination.

    Attributes:
        type (str): ``local`` (JSONL file), ``remote`` (OTLP/Phoenix) or
            ``console`` (stdout).
        file_path (Optional[str]): Target file for ``local`` (defaults to
            ``spans.jsonl``).
        endpoint (Optional[str]): OTLP collector base URL for ``remote``
            (defaults to ``http://localhost:6006``).
    """

    type: Literal["local", "remote", "console"]
    file_path: Optional[str] = None
    endpoint: Optional[str] = None


class TelemetrySettings(BaseModel):
    """OpenTelemetry settings (the enabling switch and exporter list).

    Named ``TelemetrySettings`` to avoid colliding with
    ``bat.telemetry.config.TelemetryConfig``. ``AgentApplication`` reads these
    directly and feeds them to ``TelemetryConfig.from_settings``.

    Spans are fanned out to **every** entry in ``output``, e.g.::

        telemetry:
          output:
            - type: local
              file_path: spans.jsonl
            - type: remote
              endpoint: http://localhost:6006

    Attributes:
        service_name (Optional[str]): ``service.name``; defaults to the agent
            card name.
        project_name (Optional[str]): OpenInference/Phoenix project to file
            traces under (the ``openinference.project.name`` resource
            attribute). When unset, Phoenix uses the ``default`` project. This
            is distinct from ``service_name`` (which labels spans within a
            project). Agents that share a distributed trace must use the same
            project or the trace fragments across projects.
        privacy (TelemetryPrivacy): How much of the agent's internals may
            leave the process. An ordered ladder, each level a superset of
            the one below::

                none     # export everything (default)
                content  # redact prompts, messages, completions,
                         # invocation parameters, and every tool's
                         # description, parameter schema and call arguments
                names    # also redact span (LangGraph node) names
                full     # also redact tool names

            Values replaced with ``__REDACTED__`` never leave the process.
            Token counts, span kinds, hierarchy and timing survive at every
            level, so usage/cost tracking keeps working. ``full`` empties the
            eval engine's tool-call metrics, which key off the tool name.
            Written as the level name or its ordinal; an unknown value is a
            validation error rather than a silent fallback to ``none``.
        output (List[OutputConfig]): One entry per active destination.
    """

    service_name: Optional[str] = None
    project_name: Optional[str] = None
    privacy: TelemetryPrivacy = TelemetryPrivacy.NONE
    output: List[OutputConfig] = Field(default=[])

    @field_validator("privacy", mode="before")
    @classmethod
    def _coerce_privacy(cls, value: object) -> object:
        """Accept the level name or ordinal, and reject anything else.

        A typo'd level must not silently fall back to ``none``: that would
        export in the clear exactly when someone was trying to lock the agent
        down, which is the one failure mode this setting exists to prevent.
        """
        return parse_privacy(value)


@deprecated(
    "AgentConfig is deprecated and will be removed in the next release: "
    "use bat.load_agent_config() and bat.BATAgentConfig.",
    category=FutureWarning,
)
class AgentConfig(BaseModel):
    """
    Agent Configuration, including MCP servers and remote agents.

    Attributes
    -------
        checkpoints (bool): Keep each conversation's state in memory between
            messages. Defaults to False.
        agent_card (Optional[str]): Path to the agent card JSON file. When
            unset it defaults to ``./agent.json`` (see ``AgentApplication``).
        endpoint (Optional[EndpointConfig]): Where the agent is served;
            ``endpoint.url`` is required by ``AgentApplication``.
        model (Optional[ModelConfig]): Chat model selection and settings.
        telemetry (Optional[TelemetrySettings]): OpenTelemetry settings.
        mcp_servers (List[MCPServerConfig]): List of MCP server
            configurations (``mcp-servers`` in YAML).
        remote_agents (List[RemoteAgentConfig]): List of remote agent
            configurations (``remote-agents`` in YAML).

    Methods
    -------
        is_remote_agent_required(agent_name: str) -> bool:
            Check if a remote agent is marked as required in the configuration.
        is_mcp_server_required(server_name: str) -> bool:
            Check if an MCP server is marked as required in the configuration.
        load(path: str = 'config.yaml') -> AgentConfig:
            Load the agent configuration from a YAML file.
        get_tools(mcp_server_names: List[str]) -> List[BaseTool]:
            Retrieve tools from the specified MCP servers.
        get_agent_cards(agent_names: List[str]) -> List[AgentCard]:
            Retrieve agent cards from the specified remote agents.
    """

    checkpoints: bool = Field(default=False)
    agent_card: Optional[str] = None
    endpoint: Optional[EndpointConfig] = None
    model: Optional[ModelConfig] = None
    telemetry: Optional[TelemetrySettings] = None
    mcp_servers: List[MCPServerConfig] = Field(default=[], alias="mcp-servers")
    remote_agents: List[RemoteAgentConfig] = Field(
        default=[], alias="remote-agents"
    )

    _mcp_server_connections: dict[str, MCPConnection] = {}
    _a2a_agent_connections: dict[str, A2AConnection] = {}

    _required_mcp_servers: Dict[str, bool] = {}
    _required_remote_agents: Dict[str, bool] = {}
    _mcp_servers_aliases: Dict[str, str] = {}
    _remote_agents_aliases: Dict[str, str] = {}

    def list_mcp_servers_names(self) -> List[str]:
        """List the names of all configured MCP servers.

        Returns:
            List[str]: List of MCP server names.
        """
        return [server.name for server in self.mcp_servers]

    def list_remote_agents_names(self) -> List[str]:
        """List the names of all configured remote agents.

        Returns:
            List[str]: List of remote agent names.
        """
        return [agent.name for agent in self.remote_agents]

    def is_remote_agent_required(
        self,
        agent_name: str,
    ) -> bool:
        """Check if a remote agent is marked as required in the configuration.

        Args:
            agent_name (str): The name of the remote agent.

        Returns:
            bool: True if the agent is required, False otherwise (or if the
                agent is not in the configuration).
        """
        if agent_name in self._required_remote_agents:
            return self._required_remote_agents.get(agent_name, False)
        return self._required_remote_agents.get(
            self._remote_agents_aliases.get(agent_name, ""),
            False,
        )

    def is_mcp_server_required(
        self,
        server_name: str,
    ) -> bool:
        """Check if an MCP server is marked as required in the configuration.

        Args:
            server_name (str): The name of the MCP server.

        Returns:
            bool: True if the server is required, False otherwise (or if the
                server is not in the configuration).
        """
        if server_name in self._required_mcp_servers:
            return self._required_mcp_servers.get(server_name, False)
        return self._required_mcp_servers.get(
            self._mcp_servers_aliases.get(server_name, ""),
            False,
        )

    @classmethod
    def load(
        cls,
        path: str = "config.yaml",
    ) -> Self:
        """Load the agent configuration from a YAML file. If the YAML file is
        not found, an empty configuration is used.

        Environment variables referenced as ``$VAR`` or ``${VAR}`` are expanded
        in the file before parsing, so values can be templated from the
        environment (e.g. ``port: ${PORT}``). Unset variables are left literal.

        Args:
            path (str): The path to the configuration YAML file.

        Returns:
            AgentConfig: The loaded agent configuration or an empty
                configuration if the file is not found.

        Raises:
            ValueError: If the configuration file cannot be loaded or validated.
        """
        try:
            with open(path, "r") as f:
                data = yaml.safe_load(os.path.expandvars(f.read()))
            cfg = cls.model_validate(data)
            cfg._mcp_server_connections = _build_mcp_server_connections(
                mcp_servers=cfg.mcp_servers,
            )
            cfg._a2a_agent_connections = _build_remote_agent_connections(
                remote_agents=cfg.remote_agents,
            )
            for server in cfg.mcp_servers:
                cfg._required_mcp_servers[server.name] = server.required
            for agent in cfg.remote_agents:
                cfg._required_remote_agents[agent.name] = agent.required

            asyncio.run(cfg._build_mcp_servers_aliases_map())
            asyncio.run(cfg._build_remote_agents_aliases_map())

            logger.info(
                f"Agent configuration loaded [checkpoints={cfg.checkpoints}] "
                f"[#agents={len(cfg.remote_agents)}] "
                f"[#mcp={len(cfg.mcp_servers)}]"
            )
        except FileNotFoundError:
            logger.warning(
                "Configuration file not found. The Agent won't have access "
                "to remote agents or MCP servers."
            )
            cfg = cls()
        except Exception as e:
            raise ValueError(
                f"Failed to load and validate agent configuration: {e}"
            ) from e
        return cfg

    def get_mcp_server_connection(
        self,
        server_name: str,
    ) -> MCPConnection | None:
        """Get the MCP connection for a given MCP server.

        Args:
            server_name (str): The name of the MCP server.

        Returns:
            MCPConnection | None: The MCP connection object if the MCP server is
                found, otherwise None
        """
        if server_name in self._mcp_server_connections:
            return self._mcp_server_connections[server_name]
        server_alias = self._mcp_servers_aliases.get(server_name, "")
        if server_alias in self._mcp_server_connections:
            return self._mcp_server_connections[server_alias]
        return None

    def get_a2a_agent_connection(
        self,
        agent_name: str,
    ) -> A2AConnection | None:
        """Get the A2A connection for a given remote agent name, if it uses
        A2A protocol.

        Args:
            agent_name (str): The name of the remote agent.

        Returns:
            A2AConnection | None: The A2A connection object if the agent is
                found and uses A2A protocol, otherwise None.
        """
        if agent_name in self._a2a_agent_connections:
            return self._a2a_agent_connections[agent_name]
        agent_alias = self._remote_agents_aliases.get(agent_name, "")
        if agent_alias in self._a2a_agent_connections:
            return self._a2a_agent_connections[agent_alias]
        return None

    async def list_tools(
        self,
        mcp_server_names: List[str],
    ) -> List[BaseTool]:
        """Retrieve tools from the specified MCP servers.

        Args:
            mcp_server_names (List[str]): List of MCP server names to retrieve
                tools from.

        Returns:
            List[BaseTool]: List of tools available from the specified MCP
                servers.

        Raises:
            ConnectionError: If a `required` MCP server cannot be connected to.
        """
        connections = {}
        for name in mcp_server_names:
            if conn := self.get_mcp_server_connection(name):
                connections[name] = conn

        client = MultiServerMCPClient(connections=connections)
        tools = []
        for name in mcp_server_names:
            if name in connections:
                # TODO: Parallelize this across servers
                try:
                    server_tools = await client.get_tools(server_name=name)
                    tools.extend(server_tools)
                except Exception as e:
                    if self.is_mcp_server_required(name):
                        raise ConnectionError(
                            "Failed to retrieve tools from MCP server "
                            f"'{name}': {e}"
                        ) from e
            else:
                logger.warning(f"MCP Server {name} not found in configuration.")
        return tools

    async def list_agent_cards(
        self,
        agent_names: List[str],
    ) -> Dict[str, AgentCard]:
        """Retrieve agent cards from the specified remote agents.
        If a non-required remote agent cannot be reached, it is not included
        in the result.

        Args:
            agent_names (List[str]): List of remote agent names to retrieve
                agent cards from.

        Returns:
            Dict[str, AgentCard]: Dictionary of Agent Cards available from the
                specified remote agents.

        Raises:
            ConnectionError: If a `required` remote agent cannot be
                connected to.
        """
        agent_cards = {}
        for name in agent_names:
            try:
                if a2a_conn := self.get_a2a_agent_connection(name):
                    async with AsyncClient(
                        timeout=a2a_conn.timeout
                    ) as client:
                        card_resolver = A2ACardResolver(
                            httpx_client=client,
                            base_url=a2a_conn.url,
                        )
                        agent_card = await card_resolver.get_agent_card()
                        agent_cards[name] = agent_card
                else:
                    logger.warning(
                        f"Remote Agent {name} not found in configuration."
                    )
            except Exception as e:
                if self.is_remote_agent_required(name):
                    raise ConnectionError(
                        f"Failed to retrieve agent card from remote agent "
                        f"'{name}': {e}"
                    ) from e
        return agent_cards

    async def _build_mcp_servers_aliases_map(
        self,
    ):
        """Tries a first connection attempt to all the MCP servers, filling
        the MCP server aliases map.
        Makes the program crash if at least one of the `required` MCP servers
        is not reachable.

        Raises:
            Exception: if the connection to one of the `required` MCP
                servers fails.
        """
        mcp_client = MultiServerMCPClient(
            connections=self._mcp_server_connections
        )
        aliases: Dict[str, str] = {}

        for mcp in self.mcp_servers:
            try:
                alias = await _request_mcp_name(mcp_client, mcp.name)
                aliases[alias] = mcp.name
            except Exception as e:
                if mcp.required:
                    logger.error(
                        "Failed to get name from required MCP server "
                        f"'{mcp.name}': {e}"
                    )
                    raise e
                else:
                    logger.warning(
                        "Failed to get name from MCP server "
                        f" '{mcp.name}': {e}"
                    )

        logger.debug(
            "Retrieved alias for "
            f"{len(aliases)}/{len(self.mcp_servers)} MCP Servers."
        )
        self._mcp_servers_aliases = aliases

    async def _build_remote_agents_aliases_map(
        self,
    ):
        """Tries a first connection attempt to all the agents, filling the
        agents aliases map.
        Makes the program crash if at least one of the `required` agents is
        not reachable.

        Raises:
            Exception: if the connection to one of the `required` agents fails.
        """
        aliases: Dict[str, str] = {}

        async with AsyncClient(timeout=DEFAULT_TIMEOUT) as async_client:
            for agent in self.remote_agents:
                try:
                    alias = await _request_a2a_name(async_client, agent.url)
                    aliases[alias] = agent.name
                except Exception as e:
                    if agent.required:
                        logger.error(
                            "Failed to get name from required Agent"
                            f"'{agent.name}': {e}"
                        )
                        raise e
                    else:
                        logger.warning(
                            "Failed to get name from Agent "
                            f"'{agent.name}': {e}"
                        )

        logger.debug(
            "Retrieved alias for "
            f"{len(aliases)}/{len(self.remote_agents)} Agents."
        )
        self._remote_agents_aliases = aliases


async def _request_mcp_name(
    client: MultiServerMCPClient,
    server_name: str,
) -> str:
    result = None
    error = None

    session_context = client.session(server_name)
    session = await session_context.__aenter__()
    try:
        initialized_session = await session.initialize()
        result = initialized_session.serverInfo.name
    except Exception as e:
        error = e
    finally:
        # Give the server-side HTTP transport a split second to finish
        # background writes before we forcefully tear the session down.
        await asyncio.sleep(0.1)
        await session_context.__aexit__(None, None, None)

    if result is None:
        if error:
            raise ValueError(
                f"Cannot retrieve name for {server_name} (MCP): {error}"
            )
        raise ValueError(f"Cannot retrieve name for {server_name} (MCP).")

    return result


async def _request_a2a_name(
    client: AsyncClient,
    server_url: str,
) -> str:
    card_resolver = A2ACardResolver(
        httpx_client=client,
        base_url=server_url,
    )
    agent_card = await card_resolver.get_agent_card()
    return agent_card.name


def _build_mcp_server_connections(
    mcp_servers: List[MCPServerConfig],
) -> Dict[str, MCPConnection]:
    """Build MCP server connections from configuration.

    Args:
        mcp_servers (List[MCPServerConfig]): List of MCP server configurations.

    Returns:
        dict[str, MCPConnection]: Dictionary of MCP server connections.
    """
    mcp_connections = {
        server.name: MCPConnection(
            url=server.url,
            timeout=server.timeout,
            transport="streamable_http",
        )
        for server in mcp_servers
    }
    return mcp_connections


def _build_remote_agent_connections(
    remote_agents: List[RemoteAgentConfig],
) -> Dict[str, A2AConnection]:
    """Build A2A agent connections from configuration.

    Args:
        remote_agents (List[RemoteAgentConfig]): List of remote agent
            configurations.

    Returns:
        Dict[str, A2AConnection]: Dictionary of A2A agent connections.
    """
    a2a_connections = {
        agent.name: A2AConnection(
            url=agent.url,
            timeout=agent.timeout,
        )
        for agent in remote_agents
    }
    return a2a_connections
