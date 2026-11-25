"""Fixtures shared by the scaffolding tests."""

from __future__ import annotations

import asyncio
import importlib
import runpy
import sys
from pathlib import Path

import bat
import pytest


def _forget(top_level: set[str]) -> None:
    for name in list(sys.modules):
        if name.split(".")[0] in top_level:
            del sys.modules[name]


@pytest.fixture(autouse=True)
def _no_image_settings(monkeypatch) -> None:
    """make reads DOCKER_REGISTRY, REPO and VERSION from the environment."""
    for name in ("DOCKER_REGISTRY", "REPO", "VERSION"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def floor_given_to_telemetry(monkeypatch):
    """Start a generated entrypoint and return the privacy floor it gives
    ``bat.init_telemetry``.

    ``start(project_root)`` runs a standalone agent's ``__main__.py``;
    ``start(project_root, agent)`` calls a blueprint agent's ``run()``, the
    way the dispatcher does. The real config and card load; the recorder
    stops the agent before it builds a model or binds a port.
    """
    # Every generated project brings a top-level `src`: import it fresh.
    touched = {"src"}
    recorded: list[dict] = []

    class _Started(Exception):
        pass

    def init_telemetry(config, **kwargs) -> None:
        recorded.append(kwargs)
        raise _Started

    def start(project_root: Path, agent: str | None = None) -> str:
        monkeypatch.syspath_prepend(str(project_root))
        monkeypatch.chdir(project_root)
        # The generated .env must not leak into os.environ.
        monkeypatch.setattr("bat.config.load_dotenv", lambda: None)
        monkeypatch.setattr("bat.init_telemetry", init_telemetry)
        if agent is not None:
            touched.add(agent)
            monkeypatch.setenv("CONFIG_PATH", f"{agent}/config.yaml")
        _forget(touched)
        with pytest.raises(_Started):
            if agent is None:
                runpy.run_path(
                    str(project_root / "__main__.py"), run_name="__main__"
                )
            else:
                importlib.import_module(agent).run()
        return recorded[-1]["privacy_floor"]

    yield start
    _forget(touched)


@pytest.fixture
def scaffolded_graph(monkeypatch):
    """``build(project_root, package)``: the graph ``<package>.graph`` of a
    generated project builds from ``project_root``, offline and without a
    checkpointer."""
    touched: set[str] = set()

    def build(project_root: Path, package: str):
        monkeypatch.syspath_prepend(str(project_root))
        monkeypatch.chdir(project_root)
        touched.add(package.split(".")[0])
        _forget(touched)
        graph = importlib.import_module(f"{package}.graph")
        return asyncio.run(graph.build_graph(bat.load_agent_config(), None))

    yield build
    _forget(touched)
