import logging
import os
import re
from importlib.util import find_spec
from typing import Any, Dict, List, Literal, Optional, Self, get_args
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from .telemetry.privacy import TelemetryPrivacy, parse_privacy

logger = logging.getLogger(__name__)


class EndpointConfig(BaseModel):
    """Where the agent is served. A port in `url` moves to `port`; a `url`
    without a scheme gets `http://`."""

    model_config = ConfigDict(extra="forbid")

    url: Optional[str] = None
    port: int = 9900

    @model_validator(mode="after")
    def _split_port_from_url(self) -> Self:
        if self.url:
            url = self.url if "://" in self.url else f"http://{self.url}"
            port = urlsplit(url).port
            if port is not None:
                if "port" in self.model_fields_set and self.port != port:
                    raise ValueError(
                        f"Conflicting ports: url has ':{port}' but "
                        f"endpoint.port is {self.port}. Set the port in one "
                        "place."
                    )
                self.port = port
                url = url.replace(f":{port}", "", 1)
            self.url = url.rstrip("/")
        return self


_Provider = Literal["anthropic", "deepseek", "nvidia", "ollama", "openai"]


class ModelConfig(BaseModel):
    """The chat model. MODEL, MODEL_PROVIDER and BASE_URL override it.
    `provider` is one of the five with a bat-adk extra, a subset of
    LangChain's `init_chat_model` providers."""

    model_config = ConfigDict(extra="forbid")

    provider: Optional[_Provider] = None
    name: Optional[str] = None
    base_url: Optional[str] = None
    reasoning_effort: Optional[str] = None
    service_tier: Optional[str] = None


class PostgresConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str
    schema_name: Optional[str] = Field(None, max_length=63)


class SqliteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str


class PersistenceConfig(BaseModel):
    """Where conversations are kept between messages: in memory unless
    `postgres` or `sqlite` is set. sqlite suits a single replica, since
    replicas cannot share the file."""

    # A typo, or the old `type`, must fail, not fall back to memory.
    model_config = ConfigDict(extra="forbid")

    postgres: Optional[PostgresConfig] = None
    sqlite: Optional[SqliteConfig] = None

    @model_validator(mode="after")
    def _one_database_with_its_extra(self) -> Self:
        if len(self.model_fields_set) > 1:
            raise ValueError("persistence: set postgres or sqlite, not both.")
        # Fail at startup, not on the first request.
        for name in self.model_fields_set:
            if getattr(self, name) is None:
                raise ValueError(f"persistence.{name} is empty.")
            if find_spec(f"langgraph.checkpoint.{name}") is None:
                raise ValueError(
                    f"persistence.{name} needs its extra: "
                    f"pip install 'bat-adk[{name}]'."
                )
        return self


class TelemetryOutputConfig(BaseModel):
    """One telemetry destination: a JSONL file, an OTLP collector or stdout."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["local", "remote", "console"]
    file_path: Optional[str] = None
    endpoint: Optional[str] = None


class TelemetrySettings(BaseModel):
    """OpenTelemetry settings; telemetry is on when `output` is not empty.

    `privacy` is how much of the agent's internals may leave the process,
    each level a superset of the one below: `none` (default) exports
    everything, `content` redacts prompts, messages, completions and tool
    arguments, `names` also redacts span names, `full` also tool names.
    """

    model_config = ConfigDict(extra="forbid")

    service_name: Optional[str] = None
    project_name: Optional[str] = None
    privacy: TelemetryPrivacy = TelemetryPrivacy.NONE
    output: List[TelemetryOutputConfig] = Field(default_factory=list)

    @field_validator("privacy", mode="before")
    @classmethod
    def _parse_privacy(cls, value: object) -> TelemetryPrivacy:
        # A typo must fail, not fall back to `none` and export in the clear.
        return parse_privacy(value)


class MCPServerConfig(BaseModel):
    """An MCP server. An unreachable server stops the agent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    timeout: float = 60

    @model_validator(mode="before")
    @classmethod
    def _required_is_deprecated(cls, data: object) -> object:
        if isinstance(data, dict) and "required" in data:
            logger.warning(
                "`required` in mcp-servers is deprecated and ignored: "
                "every server must answer at startup."
            )
            data = {k: v for k, v in data.items() if k != "required"}
        return data


class RemoteAgentConfig(BaseModel):
    """A remote A2A agent. An unreachable agent stops the agent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    timeout: float = 60

    @model_validator(mode="before")
    @classmethod
    def _required_is_deprecated(cls, data: object) -> object:
        if isinstance(data, dict) and "required" in data:
            logger.warning(
                "`required` in remote-agents is deprecated and ignored: "
                "every agent must answer at startup."
            )
            data = {k: v for k, v in data.items() if k != "required"}
        return data

    @model_validator(mode="before")
    @classmethod
    def _protocol_is_deprecated(cls, data: object) -> object:
        if isinstance(data, dict) and "protocol" in data:
            logger.warning(
                "`protocol` in remote-agents is deprecated and ignored: "
                "remote agents speak A2A."
            )
            data = {k: v for k, v in data.items() if k != "protocol"}
        return data


class BATAgentConfig(BaseModel):
    """What config.yaml says about the agent. Data only: the `bat.init_*`
    functions open the connections."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    agent_card: Optional[str] = None
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    persistence: PersistenceConfig = Field(default_factory=PersistenceConfig)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    mcp_servers: List[MCPServerConfig] = Field(
        default_factory=list, alias="mcp-servers"
    )
    remote_agents: List[RemoteAgentConfig] = Field(
        default_factory=list, alias="remote-agents"
    )

    @model_validator(mode="before")
    @classmethod
    def _checkpoints_is_deprecated(cls, data: object) -> object:
        if isinstance(data, dict) and "checkpoints" in data:
            logger.warning(
                "`checkpoints` is deprecated and ignored: using "
                "`persistence`, memory by default."
            )
            data = {k: v for k, v in data.items() if k != "checkpoints"}
        return data


def load_agent_config(path: Optional[str] = None) -> BATAgentConfig:
    """Load config.yaml (`CONFIG_PATH`, default ./config.yaml) without
    touching the network. `${VAR}` in its values is replaced from the
    environment; an unset VAR raises `ValueError`."""
    path = path or os.getenv("CONFIG_PATH", "./config.yaml")
    data = _read_yaml(path)
    model = _model_from_env(data.get("model") or {})
    if model:
        data["model"] = model
    return BATAgentConfig.model_validate(data)


def _read_yaml(path: str) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    if os.path.exists(path):
        with open(path) as file:
            data = _expand_vars(yaml.safe_load(file) or {})
    else:
        logger.warning(f"No config file at '{path}': using an empty config.")
    return data


def _expand_vars(value: Any) -> Any:
    """`${VAR}` in the parsed strings: a value can no longer change the YAML
    structure."""
    if isinstance(value, dict):
        result = {key: _expand_vars(item) for key, item in value.items()}
    elif isinstance(value, list):
        result = [_expand_vars(item) for item in value]
    elif isinstance(value, str):
        result = re.sub(r"\$\{(\w+)\}", _env_var, value)
    else:
        result = value
    return result


def _env_var(match: re.Match[str]) -> str:
    name = match[1]
    if name not in os.environ:
        raise ValueError(f"config.yaml uses ${{{name}}}, which is not set.")
    return os.environ[name]


def _model_from_env(model: Dict[str, object]) -> Dict[str, object]:
    """`model` with MODEL, MODEL_PROVIDER and BASE_URL applied: the
    operator sets them. MODEL may start with `provider:`; any other colon
    is part of the name."""
    result = dict(model)
    name = os.getenv("MODEL")
    provider = os.getenv("MODEL_PROVIDER")
    base_url = os.getenv("BASE_URL")
    prefix, _, rest = (name or "").partition(":")
    if not provider and rest and prefix in get_args(_Provider):
        provider, name = prefix, rest
    if name:
        result["name"] = name
    if provider:
        result["provider"] = provider
    if base_url:
        result["base_url"] = base_url
    return result
