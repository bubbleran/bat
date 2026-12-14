"""Scaffold a blueprint: one uv project holding several agents.

The project, the dispatcher, the PyInstaller spec and the packaging live once
at the root; each agent is a package right below it. ``bat init blueprint``
creates it empty and ``bat add agent`` fills it in.
"""

from __future__ import annotations

import keyword
import tomllib
from pathlib import Path

import yaml
from packaging.requirements import Requirement
from packaging.version import Version

from project import blueprint_agents, find_blueprint_root
from set.settings import set_config

from .agent import (
    BAT_ADK_VERSION,
    api_key_line,
    bat_adk_extras,
    resolve_telemetry_privacy,
)
from .agent import TEMPLATES_DIR as AGENT_TEMPLATES_DIR
from .rendering import (
    dump_yaml,
    ensure_empty_dir,
    render,
    template_files,
    write_files,
)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates" / "blueprint"


def create_blueprint_scaffold(
    target_dir: Path, *, force: bool, model_provider: str
) -> list[Path]:
    """Write an empty blueprint into ``target_dir``. The provider is set
    here because its extra lives in the one shared pyproject."""
    enclosing = find_blueprint_root(target_dir.parent)
    if enclosing is not None:
        raise ValueError(
            f"'{target_dir.parent}' is inside blueprint '{enclosing.name}'. "
            "A blueprint cannot hold another one: add an agent to it with "
            "`bat add agent`, or create the blueprint somewhere else."
        )
    ensure_empty_dir(target_dir, force=force)

    name = target_dir.name
    substitutions = {
        "BLUEPRINT_NAME": name,
        "BLUEPRINT_DESCRIPTION": f"{name.upper()} blueprint",
        "BAT_ADK_EXTRAS": bat_adk_extras(model_provider),
        "BAT_ADK_VERSION": BAT_ADK_VERSION,
        "API_KEY_LINE": api_key_line(model_provider),
    }
    files = {}
    for template in template_files(TEMPLATES_DIR):
        if template.startswith("agent/"):
            continue
        output = template.removesuffix(".template")
        # The spec is named after the blueprint, so the binary is too.
        if template == "blueprint.spec":
            output = f"{name}.spec"
        files[output] = render(TEMPLATES_DIR / template, substitutions)
    return write_files(target_dir, files, force=True)


def older_adk_warning(blueprint_root: Path) -> str | None:
    """Why a new agent would not start: the blueprint allows a bat-adk
    older than the toolkit the agent templates import."""
    pyproject = (blueprint_root / "pyproject.toml").read_text(encoding="utf-8")
    warning = None
    for dependency in tomllib.loads(pyproject)["project"]["dependencies"]:
        requirement = Requirement(dependency)
        floors = [
            Version(spec.version)
            for spec in requirement.specifier
            if spec.operator in (">=", ">", "~=")
        ]
        if (
            requirement.name == "bat-adk"
            and floors
            and max(floors) < Version(BAT_ADK_VERSION)
        ):
            warning = (
                f"{blueprint_root.name}/pyproject.toml asks for "
                f"bat-adk{requirement.specifier}, but new agents need "
                f">={BAT_ADK_VERSION}: raise it there and run `uv lock "
                "--upgrade-package bat-adk`, or this agent will not start. "
                "Agents on the previous API then import from bat.v1 "
                "(bat.v1.agent, bat.v1.prebuilt, ...)."
            )
    return warning


def _agent_port(blueprint_root: Path, name: str) -> int | None:
    config_path = blueprint_root / name / "config.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    port = (data.get("endpoint") or {}).get("port")
    return port if isinstance(port, int) else None


def _ping_test(port: int) -> list[str]:
    return ["CMD-SHELL", f"curl -fsS http://localhost:{port}/ping"]


def _compose_service(blueprint_root: Path, name: str) -> dict:
    """One image for the whole blueprint; the command selects the agent.

    The image carries no config.yaml, so the service mounts the agent's own;
    ``network_mode: host`` keeps the localhost ports between agents valid.
    """
    service: dict = {
        "image": f"${{IMAGE_TAG:-{blueprint_root.name.lower()}:dev}}",
        "build": {"context": ".", "args": {"VERSION": "${VERSION:-}"}},
        "command": [name],
        "environment": {
            "CONFIG_PATH": f"{name}/config.yaml",
            "LOG_LEVEL": "${LOG_LEVEL:-info}",
        },
        "env_file": [".env"],
        "volumes": [f"./{name}/config.yaml:/app/{name}/config.yaml:ro"],
        "network_mode": "host",
    }
    port = _agent_port(blueprint_root, name)
    if port is not None:
        service["healthcheck"] = {
            "test": _ping_test(port),
            "interval": "5s",
            "timeout": "2s",
            "retries": 5,
        }
    service["restart"] = "unless-stopped"
    return service


def _add_compose_services(
    blueprint_root: Path, agent: str, *, replace: bool
) -> Path:
    """Give every agent without one a compose service (``agent`` a new one
    on ``replace``); every other service is kept as it is."""
    path = blueprint_root / "docker-compose.yaml"
    compose = None
    if path.is_file():
        compose = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(compose, dict):
        compose = {"name": blueprint_root.name.lower()}
    services = compose.get("services") or {}
    for name in blueprint_agents(blueprint_root):
        if name not in services or (replace and name == agent):
            services[name] = _compose_service(blueprint_root, name)
    compose["services"] = services
    path.write_text(dump_yaml(compose), encoding="utf-8")
    return path


def update_compose_healthcheck(blueprint_root: Path, name: str) -> Path | None:
    """Point agent ``name``'s compose healthcheck at the port in its
    config.yaml, the rest of the file kept; None when nothing changed."""
    path = blueprint_root / "docker-compose.yaml"
    compose = None
    if path.is_file():
        compose = yaml.safe_load(path.read_text(encoding="utf-8"))
    healthcheck = None
    if isinstance(compose, dict):
        service = (compose.get("services") or {}).get(name) or {}
        healthcheck = service.get("healthcheck")
    port = _agent_port(blueprint_root, name)
    updated = None
    if (
        isinstance(healthcheck, dict)
        and port is not None
        and healthcheck.get("test") != _ping_test(port)
    ):
        healthcheck["test"] = _ping_test(port)
        path.write_text(dump_yaml(compose), encoding="utf-8")
        updated = path
    return updated


def _name_problem(name: str) -> str | None:
    """Why the dispatcher could not ``import`` ``name``, if it could not."""
    if "-" in name:
        return f"hyphens are not allowed. Use '{name.replace('-', '_')}'"
    if name[:1].isdigit():
        return "it can't start with a digit"
    if keyword.iskeyword(name):
        return "it is a Python keyword"
    if not name.isidentifier():
        return "use only letters, digits and underscores"
    return None


def add_agent_to_blueprint(
    blueprint_root: Path,
    name: str,
    *,
    port: int | None,
    model: str,
    model_provider: str,
    force: bool,
    telemetry_privacy: str | None,
    reasoning_effort: str | None,
    service_tier: str | None,
) -> list[Path]:
    """Create agent ``name`` in the blueprint. Everything but
    docker-compose.yaml finds agents by their folder.

    Raises:
        ValueError: If ``name`` is not importable as a Python module, or an
            agent with that name already exists.
    """
    directory = name.lower()
    problem = _name_problem(directory)
    if problem:
        raise ValueError(f"'{name}' can't be an agent name: {problem}.")
    floor = resolve_telemetry_privacy(telemetry_privacy)

    existing = blueprint_agents(blueprint_root)
    if directory in existing and not force:
        raise ValueError(
            f"Blueprint '{blueprint_root.name}' already has an agent named "
            f"'{directory}'."
        )
    if port is None:
        ports = [_agent_port(blueprint_root, agent) for agent in existing]
        port = max((p for p in ports if p), default=9899) + 1

    substitutions = {
        "AGENT_NAME": directory,
        "BLUEPRINT_NAME": blueprint_root.name,
        "PORT": str(port),
        "MODEL": model,
        "MODEL_PROVIDER": model_provider,
        "TELEMETRY_PRIVACY_FLOOR": floor,
    }
    files = {
        template: render(TEMPLATES_DIR / "agent" / template, substitutions)
        for template in template_files(TEMPLATES_DIR / "agent")
    }
    for template in ("agent.json.template", "src/__init__.py", "src/graph.py"):
        files[template.removesuffix(".template")] = render(
            AGENT_TEMPLATES_DIR / template, substitutions
        )

    agent_dir = blueprint_root / directory
    written = write_files(agent_dir, files, force=force)
    set_config(
        agent_dir,
        {
            "model.reasoning_effort": reasoning_effort,
            "model.service_tier": service_tier,
        },
    )
    return [
        *written,
        _add_compose_services(blueprint_root, directory, replace=force),
    ]
