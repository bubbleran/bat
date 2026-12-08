"""Tests for `bat add agent`: creating an agent inside a blueprint and
registering it everywhere the blueprint tracks agents."""

from __future__ import annotations

from pathlib import Path

import bat
import yaml
from typer.testing import CliRunner

from cli import app
from create.agent import BAT_ADK_VERSION

runner = CliRunner()


def _blueprint(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "blueprint", "demo"])
    assert result.exit_code == 0, result.output
    root = tmp_path / "demo"
    monkeypatch.chdir(root)
    return root


def test_add_agent_creates_the_agent_package(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(app, ["add", "agent", "netops"])

    assert result.exit_code == 0, result.output
    agent = root / "netops"
    for name in [
        "__init__.py",
        "app.py",
        "agent.json",
        "config.yaml",
        "src/__init__.py",
        "src/graph.py",
    ]:
        assert (agent / name).exists(), f"Missing agent file: {name}"
    assert not (agent / "src" / "llm_clients").exists()
    app_py = (agent / "app.py").read_text(encoding="utf-8")
    assert "bat.BATAgentServer(" in app_py
    assert '"/ping"' in app_py
    # Everything that belongs to the blueprint must NOT be duplicated here.
    for name in ["pyproject.toml", "Dockerfile", "Makefile", "__main__.py"]:
        assert not (agent / name).exists(), f"{name} belongs to the blueprint"


def test_add_agent_config_points_at_its_own_card_and_port(
    tmp_path, monkeypatch
) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops", "--port", "9309"])

    config = yaml.safe_load((root / "netops" / "config.yaml").read_text())
    # The process runs from the blueprint root, so the card path is relative
    # to it, not to the agent directory.
    assert config["agent_card"] == "netops/agent.json"
    assert config["endpoint"]["port"] == 9309


def test_a_blueprint_agents_graph_is_one_the_executor_serves(
    tmp_path, monkeypatch, scaffolded_graph
) -> None:
    """Built from the blueprint root, as the dispatcher runs it."""
    monkeypatch.chdir(tmp_path)
    ollama = ["--model-provider", "ollama"]
    runner.invoke(app, ["init", "blueprint", "demo", *ollama])
    monkeypatch.chdir(tmp_path / "demo")
    runner.invoke(app, ["add", "agent", "netops", *ollama])
    monkeypatch.setenv("CONFIG_PATH", "netops/config.yaml")

    graph = scaffolded_graph(tmp_path / "demo", "netops.src")

    bat.BATAgentExecutor(graph, "netops")


def test_add_agent_warns_when_the_blueprint_pins_an_older_adk(
    tmp_path, monkeypatch
) -> None:
    """A blueprint from an earlier bat-cli locks a bat-adk without the
    toolkit the new agent imports."""
    root = _blueprint(tmp_path, monkeypatch)
    pyproject = root / "pyproject.toml"
    old = pyproject.read_text(encoding="utf-8").replace(
        f">={BAT_ADK_VERSION}", ">=2026.10.9a0"
    )
    pyproject.write_text(old, encoding="utf-8")

    result = runner.invoke(app, ["add", "agent", "netops"])

    assert result.exit_code == 0, result.output
    assert "bat-adk>=2026.10.9a0" in result.output
    assert f">={BAT_ADK_VERSION}" in result.output
    assert "uv lock --upgrade-package bat-adk" in result.output
    assert "import from bat.v1" in result.output


def test_add_agent_does_not_warn_on_a_current_blueprint(
    tmp_path, monkeypatch
) -> None:
    _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(app, ["add", "agent", "netops"])

    assert "uv lock --upgrade-package bat-adk" not in result.output


def test_compose_services_share_one_image(tmp_path, monkeypatch) -> None:
    """One binary serves every agent, so every service runs the same image;
    only the command and the config differ."""
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops"])
    runner.invoke(app, ["add", "agent", "hermes"])

    services = yaml.safe_load((root / "docker-compose.yaml").read_text())[
        "services"
    ]
    assert services["netops"]["image"] == "${IMAGE_TAG:-demo:dev}"
    assert services["hermes"]["image"] == "${IMAGE_TAG:-demo:dev}"


def test_compose_service_mounts_the_agents_own_config(
    tmp_path, monkeypatch
) -> None:
    """The image carries no config.yaml; without the mount the agent has no
    endpoint to bind and refuses to start."""
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops"])

    service = yaml.safe_load((root / "docker-compose.yaml").read_text())[
        "services"
    ]["netops"]
    assert service["volumes"] == [
        "./netops/config.yaml:/app/netops/config.yaml:ro"
    ]


def test_compose_healthcheck_probes_the_agents_port(
    tmp_path, monkeypatch
) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops", "--port", "9309"])

    service = yaml.safe_load((root / "docker-compose.yaml").read_text())[
        "services"
    ]["netops"]
    assert "http://localhost:9309/ping" in " ".join(
        service["healthcheck"]["test"]
    )


def test_add_agent_registers_an_agent_directory_added_by_hand(
    tmp_path, monkeypatch
) -> None:
    """The agents on disk are the registry: one created without the CLI gets
    a compose service when the next agent is added."""
    root = _blueprint(tmp_path, monkeypatch)
    hermes = root / "hermes"
    hermes.mkdir()
    (hermes / "config.yaml").write_text(
        "endpoint:\n  port: 9302\n", encoding="utf-8"
    )
    (hermes / "agent.json").write_text("{}\n", encoding="utf-8")

    runner.invoke(app, ["add", "agent", "netops"])

    compose = yaml.safe_load((root / "docker-compose.yaml").read_text())
    assert sorted(compose["services"]) == ["hermes", "netops"]


def test_add_agent_leaves_a_nested_project_out_of_the_dispatcher(
    tmp_path, monkeypatch
) -> None:
    """A directory with its own pyproject.toml is a separate project (like
    automation's cluster-view), not one of the blueprint's agents."""
    root = _blueprint(tmp_path, monkeypatch)
    nested = root / "cluster_view"
    nested.mkdir()
    for name, content in [
        ("pyproject.toml", "[project]\nname='cluster-view'\n"),
        ("config.yaml", "endpoint:\n  port: 9901\n"),
        ("agent.json", "{}\n"),
    ]:
        (nested / name).write_text(content, encoding="utf-8")

    runner.invoke(app, ["add", "agent", "netops"])

    compose = yaml.safe_load((root / "docker-compose.yaml").read_text())
    assert sorted(compose["services"]) == ["netops"]


def test_add_agent_registers_a_compose_service(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops"])

    compose = yaml.safe_load((root / "docker-compose.yaml").read_text())
    service = compose["services"]["netops"]
    assert service["command"] == ["netops"]
    assert service["environment"]["CONFIG_PATH"] == "netops/config.yaml"


def test_adding_a_second_agent_keeps_the_first(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops"])
    result = runner.invoke(app, ["add", "agent", "hermes"])

    assert result.exit_code == 0, result.output

    compose = yaml.safe_load((root / "docker-compose.yaml").read_text())
    assert sorted(compose["services"]) == ["hermes", "netops"]

    assert (root / "netops" / "app.py").exists()
    assert (root / "hermes" / "app.py").exists()


def test_second_agent_takes_the_next_free_port(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    runner.invoke(app, ["add", "agent", "netops", "--port", "9309"])
    runner.invoke(app, ["add", "agent", "hermes"])

    config = yaml.safe_load((root / "hermes" / "config.yaml").read_text())
    assert config["endpoint"]["port"] == 9310


def test_add_agent_outside_a_blueprint_is_rejected(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["add", "agent", "netops"])

    assert result.exit_code != 0
    assert "bat init blueprint" in result.output


def test_add_agent_rejects_a_duplicate_name(tmp_path, monkeypatch) -> None:
    _blueprint(tmp_path, monkeypatch)
    runner.invoke(app, ["add", "agent", "netops"])

    result = runner.invoke(app, ["add", "agent", "netops"])

    assert result.exit_code != 0
    assert "already" in result.output


def test_add_agent_rejects_a_name_that_is_not_importable(
    tmp_path, monkeypatch
) -> None:
    """The directory becomes a Python package the dispatcher imports, so a
    dash would produce a module name nothing can import."""
    _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(app, ["add", "agent", "cluster-view"])

    assert result.exit_code != 0
    assert "hyphens are not allowed" in result.output
    assert "Use 'cluster_view'" in result.output


def test_add_agent_suggests_a_name_for_one_starting_with_a_digit(
    tmp_path, monkeypatch
) -> None:
    _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(app, ["add", "agent", "5gcore"])

    assert result.exit_code != 0
    assert "can't start with a digit" in result.output


def test_add_agent_rejects_a_python_keyword(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(app, ["add", "agent", "class"])

    assert result.exit_code != 0
    assert "is a Python keyword" in result.output
    assert not (root / "class").exists()


def test_blueprint_agent_passes_no_floor_by_default(
    tmp_path, monkeypatch, floor_given_to_telemetry
) -> None:
    root = _blueprint(tmp_path, monkeypatch)
    runner.invoke(app, ["add", "agent", "netops"])

    assert floor_given_to_telemetry(root, "netops") == "none"


def test_each_blueprint_agent_has_its_own_floor(
    tmp_path, monkeypatch, floor_given_to_telemetry
) -> None:
    """The floor is an argument of each agent's init_telemetry, so agents
    sharing one binary still have their own."""
    root = _blueprint(tmp_path, monkeypatch)
    runner.invoke(
        app, ["add", "agent", "netops", "--privacy", "names"]
    )
    runner.invoke(app, ["add", "agent", "hermes"])

    assert floor_given_to_telemetry(root, "netops") == "names"
    assert floor_given_to_telemetry(root, "hermes") == "none"


def test_add_agent_rejects_an_unknown_floor_before_writing(
    tmp_path, monkeypatch
) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(
        app, ["add", "agent", "netops", "--privacy", "secret"]
    )

    assert result.exit_code != 0
    assert "secret" in result.output
    assert not (root / "netops").exists()


def test_add_agent_keeps_the_services_written_by_hand(
    tmp_path, monkeypatch
) -> None:
    """Only the new agent's service is added: other services, and edits to
    an agent's own, are left as they are."""
    root = _blueprint(tmp_path, monkeypatch)
    runner.invoke(app, ["add", "agent", "netops"])
    compose_path = root / "docker-compose.yaml"
    compose = yaml.safe_load(compose_path.read_text())
    compose["services"]["phoenix"] = {"image": "arizephoenix/phoenix"}
    compose["services"]["netops"]["environment"]["LOG_LEVEL"] = "debug"
    compose_path.write_text(yaml.safe_dump(compose, sort_keys=False))

    runner.invoke(app, ["add", "agent", "hermes"])

    services = yaml.safe_load(compose_path.read_text())["services"]
    assert services["phoenix"] == {"image": "arizephoenix/phoenix"}
    assert services["netops"]["environment"]["LOG_LEVEL"] == "debug"
    assert list(services) == ["netops", "phoenix", "hermes"]


def test_add_agent_writes_the_model_tuning_given(tmp_path, monkeypatch) -> None:
    root = _blueprint(tmp_path, monkeypatch)

    result = runner.invoke(
        app,
        [
            "add",
            "agent",
            "netops",
            "--model",
            "gpt-5-mini",
            "--reasoning-effort",
            "low",
            "--service-tier",
            "flex",
        ],
    )

    assert result.exit_code == 0, result.output
    model = yaml.safe_load((root / "netops" / "config.yaml").read_text())
    assert model["model"]["reasoning_effort"] == "low"
    assert model["model"]["service_tier"] == "flex"
