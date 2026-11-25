"""Scaffold a standalone agent: one uv project, one agent."""

import re
from pathlib import Path

from project import PRIVACY_LEVELS
from set.settings import set_config

from .rendering import ensure_empty_dir, render, template_files, write_files

# Naming a pre-release lets the resolver pick one at all (PEP 440).
# Keep in sync with the bat-adk floor in cli/pyproject.toml.
BAT_ADK_VERSION = "2026.11.25a0"

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates" / "agent"

# The env var each provider's SDK reads its API key from.
PROVIDER_API_KEY_VAR = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "nvidia": "NVIDIA_API_KEY",
}

def _words(raw: str) -> list[str]:
    """``raw`` split at case changes and non-alphanumerics: RNGClient ->
    RNG, Client."""
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", raw)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced)
    return re.findall(r"[A-Za-z0-9]+", spaced)


def _project_name(raw: str) -> str:
    words = [word.lower() for word in _words(raw)]
    if len(words) > 1 and words[-1] == "agent":
        words.pop()
    return "-".join(words) or "agent"


def bat_adk_extras(model_provider: str) -> str:
    """``telemetry`` makes the SDK emit the spans `bat eval` reads; the
    provider's extra brings its LangChain integration."""
    provider = model_provider.lower()
    if provider in {*PROVIDER_API_KEY_VAR, "ollama"}:
        return f"{provider},telemetry"
    return "telemetry"


def api_key_line(model_provider: str) -> str:
    key_var = PROVIDER_API_KEY_VAR.get(model_provider.lower())
    if key_var:
        return f"{key_var}="
    return f"# The '{model_provider}' provider needs no API key."


def resolve_telemetry_privacy(level: str | None) -> str:
    """The ``telemetry_privacy_floor`` a scaffolded agent passes, ``none``
    by default.

    Raises:
        ValueError: On an unknown level, which bat-adk would silently read
            as ``none`` and so export in the clear.
    """
    if level is None:
        return "none"
    normalized = level.strip().lower()
    if normalized not in PRIVACY_LEVELS:
        raise ValueError(
            f"Unknown telemetry privacy level {level!r}; "
            f"expected one of {', '.join(PRIVACY_LEVELS)}."
        )
    return normalized


def create_agent_scaffold(
    target_dir: Path,
    *,
    force: bool,
    port: int,
    model: str,
    model_provider: str,
    telemetry_privacy: str | None,
    reasoning_effort: str | None,
    service_tier: str | None,
) -> list[Path]:
    """Write a standalone agent into ``target_dir``, named after it."""
    floor = resolve_telemetry_privacy(telemetry_privacy)
    ensure_empty_dir(target_dir, force=force)

    project = _project_name(target_dir.name)
    substitutions = {
        "AGENT_NAME": target_dir.name,
        "PROJECT_NAME": project,
        "PROJECT_DESCRIPTION": f"{project.upper()} Agent",
        "BAT_ADK_EXTRAS": bat_adk_extras(model_provider),
        "BAT_ADK_VERSION": BAT_ADK_VERSION,
        "PORT": str(port),
        "MODEL": model,
        "MODEL_PROVIDER": model_provider,
        "API_KEY_LINE": api_key_line(model_provider),
        "TELEMETRY_PRIVACY_FLOOR": floor,
    }
    files = {
        name.removesuffix(".template"): render(
            TEMPLATES_DIR / name, substitutions
        )
        for name in template_files(TEMPLATES_DIR)
    }
    written = write_files(target_dir, files, force=True)
    set_config(
        target_dir,
        {
            "model.reasoning_effort": reasoning_effort,
            "model.service_tier": service_tier,
        },
    )
    return written
