from pathlib import Path

import bat
import yaml
from typer.testing import CliRunner

from cli import app
from create.rendering import template_files

runner = CliRunner()


def test_create_new_agent_requires_name(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "agent"])

    assert result.exit_code != 0


def test_init_agent_leaves_the_model_tuning_to_the_provider(
    tmp_path, monkeypatch
) -> None:
    """Both stay commented out: a reasoning effort breaks any model that
    does not reason."""
    monkeypatch.chdir(tmp_path)

    assert runner.invoke(app, ["init", "agent", "api"]).exit_code == 0

    config = yaml.safe_load(Path("api", "config.yaml").read_text())
    assert config["model"] == {"provider": "openai", "name": "gpt-6-luna"}


def test_template_files_ignore_bytecode_cache(tmp_path) -> None:
    templates_dir = tmp_path / "templates" / "agent"
    cache_dir = templates_dir / "__pycache__"
    cache_dir.mkdir(parents=True)
    (cache_dir / "README.cpython-313.pyc").write_bytes(b"\xf3\x00\x00\x00")
    (templates_dir / "README.md").write_text("hello\n", encoding="utf-8")

    assert template_files(templates_dir) == ["README.md"]


def test_create_new_agent_custom_name(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "agent", "demo_agent"])

    assert result.exit_code == 0

    root = Path("demo_agent")
    assert root.exists()

    expected_files = [
        root / "__main__.py",
        root / "src" / "__init__.py",
        root / "src" / "graph.py",
        root / "tests" / "__init__.py",
        root / "agent.json",
        root / "agent.spec",
        root / "config.yaml",
        root / "Dockerfile",
        root / "Makefile",
        root / "pyproject.toml",
        root / "README.md",
        root / ".env",
        root / ".python-version",
        root / ".dockerignore",
    ]

    for file_path in expected_files:
        assert file_path.exists(), f"Missing scaffold file: {file_path}"

    pyproject_content = (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "[project]" in pyproject_content
    assert 'name = "demo"' in pyproject_content
    assert 'version = "1.0.0"' in pyproject_content
    assert 'description = "DEMO Agent"' in pyproject_content
    assert 'readme = "README.md"' in pyproject_content
    assert 'requires-python = ">=3.12"' in pyproject_content
    # The default provider is openai; `telemetry` is always pinned so the
    # scaffolded agent emits the spans `bat eval` reads usage back from.
    assert '"bat-adk[openai,telemetry]>=2026.11.25a0"' in pyproject_content

    agent_json_content = (root / "agent.json").read_text(encoding="utf-8")
    assert '"version": "1.0.0"' in agent_json_content
    assert '"name": "demo_agent"' in agent_json_content
    assert '"description": ""' in agent_json_content
    assert '"skills": []' in agent_json_content
    assert '"defaultInputModes"' in agent_json_content
    assert '"defaultOutputModes"' in agent_json_content
    assert '"capabilities"' in agent_json_content

    dockerfile_content = (root / "Dockerfile").read_text(encoding="utf-8")
    assert "strip dist/demo" in dockerfile_content
    assert 'ENTRYPOINT ["./demo"]' in dockerfile_content

    makefile_content = (root / "Makefile").read_text(encoding="utf-8")
    assert "REPO ?= demo_agent" in makefile_content
    assert "Building demo_agent Docker image" in makefile_content

    agent_spec_content = (root / "agent.spec").read_text(encoding="utf-8")
    assert "name='demo'" in agent_spec_content

    assert not (root / ".env.template").exists()

    # Endpoint/model now live in config.yaml; .env carries only the API key.
    config_content = (root / "config.yaml").read_text(encoding="utf-8")
    assert "port: 9900" in config_content
    assert "name: gpt-6-luna" in config_content
    assert "provider: openai" in config_content
    assert "telemetry:" in config_content
    assert "type: memory" in config_content
    assert "checkpoints" not in config_content

    env_content = (root / ".env").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=" in env_content
    assert "MODEL=" not in env_content
    assert "PORT=" not in env_content

    graph_content = (root / "src" / "graph.py").read_text(encoding="utf-8")
    assert "async def build_graph(" in graph_content
    assert "create_agent(" in graph_content
    assert not (root / "src" / "llm_clients").exists()



def test_the_scaffolded_graph_is_one_the_executor_serves(
    tmp_path, monkeypatch, scaffolded_graph
) -> None:
    """With no MCP server, remote agent, model server or API key."""
    monkeypatch.chdir(tmp_path)
    runner.invoke(
        app, ["init", "agent", "demo_agent", "--model-provider", "ollama"]
    )

    graph = scaffolded_graph(tmp_path / "demo_agent", "src")

    bat.BATAgentExecutor(graph, "demo_agent")  # raises without `messages`

def test_create_new_agent_pyproject_name_from_camel_case(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "agent", "RNGAgent"])

    assert result.exit_code == 0
    # The created directory is always lowercased; directory-derived names
    # (here the pyproject name) follow that lowercase folder name.
    pyproject_content = Path("rngagent", "pyproject.toml").read_text(
        encoding="utf-8"
    )
    assert 'name = "rngagent"' in pyproject_content


def test_create_new_agent_lowercases_the_directory(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["init", "agent", "SLA-agent"])

    assert result.exit_code == 0

    # Directory name is lowercased ...
    root = Path("sla-agent")
    assert root.exists()
    assert not Path("SLA-agent").exists()

    # Directory-derived names follow the lowercase folder name.
    agent_json_content = (root / "agent.json").read_text(encoding="utf-8")
    assert '"name": "sla-agent"' in agent_json_content
    makefile_content = (root / "Makefile").read_text(encoding="utf-8")
    assert "REPO ?= sla-agent" in makefile_content








def test_create_new_agent_errors_for_non_empty_target_without_force(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    target = Path("api")
    target.mkdir()
    (target / "keep.txt").write_text("do-not-touch", encoding="utf-8")

    result = runner.invoke(app, ["init", "agent", "api"])

    assert result.exit_code == 1
    assert "already exists and is not empty" in result.output


def test_create_new_agent_with_force_overwrites_existing_graph(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    first = runner.invoke(app, ["init", "agent", "api"])
    assert first.exit_code == 0

    graph_path = Path("api", "src", "graph.py")
    original_graph = graph_path.read_text(encoding="utf-8")
    graph_path.write_text("# stale", encoding="utf-8")

    second = runner.invoke(app, ["init", "agent", "api", "--force"])
    assert second.exit_code == 0

    assert graph_path.read_text(encoding="utf-8") == original_graph




def test_create_new_agent_writes_custom_config_values(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        app,
        [
            "init",
            "agent",
            "envagent",
            "--port",
            "8088",
            "--model",
            "gpt-4.1-mini",
            "--model-provider",
            "openai",
        ],
    )

    assert result.exit_code == 0
    # The CLI options now populate config.yaml, not .env.
    config_file = Path("envagent", "config.yaml").read_text(encoding="utf-8")
    assert "port: 8088" in config_file
    assert "name: gpt-4.1-mini" in config_file
    assert "provider: openai" in config_file

    env_file = Path("envagent", ".env").read_text(encoding="utf-8")
    assert "OPENAI_API_KEY=" in env_file
    assert "MODEL=" not in env_file
    assert not Path("envagent", ".env.template").exists()








def test_build_command_runs_docker_build(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd, check, cwd, **kwargs):
        captured["cmd"] = cmd
        captured["check"] = check
        captured["cwd"] = cwd
        return None

    monkeypatch.setattr("image.subprocess.run", fake_run)

    agent = tmp_path / "agent"
    agent.mkdir()
    (agent / "Dockerfile").write_text("FROM scratch\n", encoding="utf-8")
    monkeypatch.chdir(agent)
    result = runner.invoke(
        app,
        [
            "build",
            "--docker-registry",
            "hub.bubbleran.com",
            "--repo",
            "orama/labs/rng-agent",
            "--version",
            "v1.2.3",
        ],
    )

    assert result.exit_code == 0
    assert captured["cmd"] == [
        "docker",
        "build",
        "--build-arg",
        "VERSION=v1.2.3",
        "--tag",
        "hub.bubbleran.com/orama/labs/rng-agent:v1.2.3",
        ".",
    ]
    assert captured["check"] is True
    assert captured["cwd"] == agent.resolve()
    assert (
        "Docker image built successfully: hub.bubbleran.com/orama/labs/rng-agent:v1.2.3"
        in result.output
    )


def test_push_command_runs_docker_push(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    def fake_run(cmd, check, cwd, **kwargs):
        captured["cmd"] = cmd
        captured["check"] = check
        captured["cwd"] = cwd
        return None

    monkeypatch.setattr("image.subprocess.run", fake_run)

    agent = tmp_path / "agent"
    agent.mkdir()
    monkeypatch.chdir(agent)
    result = runner.invoke(
        app,
        [
            "push",
            "--docker-registry",
            "hub.bubbleran.com",
            "--repo",
            "orama/labs/rng-agent",
            "--version",
            "latest",
        ],
    )

    assert result.exit_code == 0
    assert captured["cmd"] == [
        "docker",
        "push",
        "hub.bubbleran.com/orama/labs/rng-agent:latest",
    ]
    assert captured["check"] is True
    assert captured["cwd"] == agent.resolve()
    assert (
        "Docker image pushed successfully: hub.bubbleran.com/orama/labs/rng-agent:latest"
        in result.output
    )


def test_build_needs_a_makefile_or_a_dockerfile(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(app, ["build"])

    assert result.exit_code == 1
    assert "Dockerfile not found" in result.output


def test_set_config_and_image_on_a_standalone_agent(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    init_result = runner.invoke(app, ["init", "agent", "api"])
    assert init_result.exit_code == 0

    monkeypatch.chdir("api")
    config_result = runner.invoke(
        app,
        [
            "set",
            "config",
            "--port",
            "8080",
            "--model",
            "gpt-4.1-mini",
            "--model-provider",
            "openai",
        ],
    )
    image_result = runner.invoke(
        app,
        [
            "set",
            "image",
            "--docker-registry",
            "hub.bubbleran.com",
            "--repo",
            "orama/labs/demo",
        ],
    )

    assert config_result.exit_code == 0, config_result.output
    assert image_result.exit_code == 0, image_result.output

    # Endpoint/model land in config.yaml.
    import yaml

    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    assert config["endpoint"]["port"] == 8080
    assert config["model"]["name"] == "gpt-4.1-mini"
    assert config["model"]["provider"] == "openai"

    # The image settings go to the Makefile, where make reads them too.
    makefile = Path("Makefile").read_text(encoding="utf-8")
    assert "DOCKER_REGISTRY ?= hub.bubbleran.com\n" in makefile
    assert "REPO ?= orama/labs/demo\n" in makefile
    env_content = Path(".env").read_text(encoding="utf-8")
    assert "BAT_DOCKER" not in env_content
    assert "MODEL=" not in env_content
    assert "PORT=" not in env_content


def test_set_config_requires_config_yaml_when_missing(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    init_result = runner.invoke(app, ["init", "agent", "api"])
    assert init_result.exit_code == 0

    Path("api", "config.yaml").unlink()

    monkeypatch.chdir("api")
    result = runner.invoke(app, ["set", "config", "--port", "7777"])

    assert result.exit_code == 1
    assert "Missing: config.yaml" in result.output


def test_set_config_requires_agent_root(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["set", "config", "--port", "7777"])

    assert result.exit_code == 1
    assert "config.yaml" in result.output


def test_set_config_requires_at_least_one_option(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    init_result = runner.invoke(app, ["init", "agent", "api"])
    assert init_result.exit_code == 0

    monkeypatch.chdir("api")
    result = runner.invoke(app, ["set", "config"])

    assert result.exit_code == 1
    assert "Provide at least one option to set" in result.output


def test_agent_passes_no_floor_by_default(
    tmp_path, monkeypatch, floor_given_to_telemetry
) -> None:
    """Without the flag the floor is init_telemetry's own default: none,
    and config.yaml alone decides."""
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["init", "agent", "demo_agent"])

    assert floor_given_to_telemetry(tmp_path / "demo_agent") == "none"


def test_agent_passes_the_requested_floor(
    tmp_path, monkeypatch, floor_given_to_telemetry
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app,
        ["init", "agent", "demo_agent", "--privacy", "Content"],
    )

    assert result.exit_code == 0, result.output
    assert floor_given_to_telemetry(tmp_path / "demo_agent") == (
        "content"
    )


def test_agent_rejects_an_unknown_telemetry_floor(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    result = runner.invoke(
        app, ["init", "agent", "demo_agent", "--privacy", "secret"]
    )

    assert result.exit_code != 0
    assert "secret" in result.output
    assert not Path("demo_agent").exists()


def test_no_placeholder_survives_in_a_scaffolded_agent(
    tmp_path, monkeypatch
) -> None:
    """Same guard as for blueprints: an unreplaced placeholder, or one a
    Markdown formatter mangled into bold, must not reach a new agent."""
    import re

    placeholder = re.compile(r"(__|\*\*)[A-Z][A-Z_]*[A-Z](__|\*\*)")
    monkeypatch.chdir(tmp_path)
    runner.invoke(app, ["init", "agent", "demo_agent"])

    leftovers = {
        str(path.relative_to(tmp_path)): placeholder.findall(
            path.read_text(encoding="utf-8")
        )
        for path in (tmp_path / "demo_agent").rglob("*")
        if path.is_file()
    }

    assert {name: found for name, found in leftovers.items() if found} == {}
