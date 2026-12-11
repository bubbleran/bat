import asyncio

import pytest
from pydantic import ValidationError

from bat.config import ModelConfig, load_agent_config


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for name in ("MODEL", "MODEL_PROVIDER", "BASE_URL", "CONFIG_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)


def _write(tmp_path, text):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return str(path)


def test_loads_inside_a_running_loop(tmp_path):
    path = _write(
        tmp_path,
        "mcp-servers:\n  - name: m\n    url: http://localhost:1/mcp\n"
        "remote-agents:\n  - name: a\n    url: http://localhost:2\n",
    )

    async def main():
        return load_agent_config(path)

    config = asyncio.run(main())

    assert [s.name for s in config.mcp_servers] == ["m"]
    assert [a.name for a in config.remote_agents] == ["a"]


def test_model_env_overrides_config(tmp_path, monkeypatch):
    path = _write(tmp_path, "model:\n  provider: openai\n  name: gpt-4.1\n")
    monkeypatch.setenv("MODEL", "ollama:llama3.1:8b")
    monkeypatch.setenv("BASE_URL", "http://localhost:11434")

    model = load_agent_config(path).model

    assert (model.provider, model.name) == ("ollama", "llama3.1:8b")
    assert model.base_url == "http://localhost:11434"


def test_model_provider_env_keeps_the_colon_in_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL", "llama3.1:8b")
    monkeypatch.setenv("MODEL_PROVIDER", "ollama")

    model = load_agent_config(_write(tmp_path, "")).model

    assert (model.provider, model.name) == ("ollama", "llama3.1:8b")


def test_model_env_tag_keeps_the_config_provider(tmp_path, monkeypatch):
    path = _write(tmp_path, "model:\n  provider: ollama\n  name: llama3\n")
    monkeypatch.setenv("MODEL", "qwen3:8b")

    model = load_agent_config(path).model

    assert (model.provider, model.name) == ("ollama", "qwen3:8b")


def test_vars_are_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("DB", "postgresql://db/agent")
    text = "persistence:\n  postgres:\n    url: ${DB}\n"
    persistence = load_agent_config(_write(tmp_path, text)).persistence

    assert persistence.postgres.url == "postgresql://db/agent"


def test_a_var_value_cannot_change_the_yaml(tmp_path, monkeypatch):
    monkeypatch.setenv("PG_PASSWORD", "s3cret #1")
    text = "persistence:\n  postgres:\n    url: pg://u:${PG_PASSWORD}@db\n"
    postgres = load_agent_config(_write(tmp_path, text)).persistence.postgres

    assert postgres.url == "pg://u:s3cret #1@db"


def test_an_unset_var_is_an_error(tmp_path):
    text = "persistence:\n  postgres:\n    url: pg://u:${PG_UNSET}@db\n"

    with pytest.raises(ValueError, match="PG_UNSET"):
        load_agent_config(_write(tmp_path, text))


def test_postgres_schema_name_is_read(tmp_path):
    text = (
        "persistence:\n  postgres:\n    url: postgresql://pg:5432\n"
        "    schema_name: netops.cannes\n"
    )
    postgres = load_agent_config(_write(tmp_path, text)).persistence.postgres

    assert postgres.schema_name == "netops.cannes"


def test_missing_file_gives_an_empty_config(tmp_path):
    config = load_agent_config(str(tmp_path / "nope.yaml"))

    assert config.model == ModelConfig()
    assert config.endpoint.port == 9900


def test_checkpoints_false_still_means_memory(tmp_path):
    config = load_agent_config(_write(tmp_path, "checkpoints: false\n"))

    assert (config.persistence.postgres, config.persistence.sqlite) == (
        None,
        None,
    )


@pytest.mark.parametrize(
    "text",
    [
        "  type: memory\n",
        "  postgres:\n",
        "  postgres: {}\n",
        "  postgres: {url: postgresql://db}\n  sqlite: {file: a.db}\n",
        "  postgres: {url: postgresql://db, schema_name: " + "a" * 64 + "}\n",
    ],
)
def test_a_wrong_persistence_stops_the_load(tmp_path, text):
    with pytest.raises(ValidationError, match="persistence"):
        load_agent_config(_write(tmp_path, "persistence:\n" + text))


def test_persistence_wins_over_checkpoints(tmp_path):
    text = "checkpoints: true\npersistence:\n  sqlite:\n    file: /d/a.db\n"
    persistence = load_agent_config(_write(tmp_path, text)).persistence

    assert persistence.sqlite.file == "/d/a.db"


@pytest.mark.parametrize(
    "text",
    [
        "modle: {}\n",
        "endpoint:\n  prot: 9900\n",
        "model:\n  nme: gpt\n",
        "telemetry:\n  output:\n    - {type: local, path: a.jsonl}\n",
        "remote-agents:\n  - {name: a, url: http://a, timout: 5}\n",
    ],
)
def test_an_unknown_key_stops_the_load(tmp_path, text):
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        load_agent_config(_write(tmp_path, text))


def test_deprecated_keys_are_dropped(tmp_path):
    text = (
        "remote-agents:\n"
        "  - {name: a, url: http://a, protocol: a2a, required: false}\n"
        "mcp-servers:\n"
        "  - {name: m, url: http://m, required: false}\n"
    )
    config = load_agent_config(_write(tmp_path, text))

    assert (config.remote_agents[0].name, config.mcp_servers[0].name) == (
        "a",
        "m",
    )


def test_a_database_without_its_extra_stops_the_load(tmp_path, monkeypatch):
    monkeypatch.setattr("bat.config.find_spec", lambda name: None)
    text = "persistence:\n  sqlite:\n    file: a.db\n"
    hint = r"pip install 'bat-adk\[sqlite\]'"

    with pytest.raises(ValidationError, match=hint):
        load_agent_config(_write(tmp_path, text))


@pytest.mark.parametrize(
    ("url", "port"),
    [("http://localhost:9300/", 9300), ("localhost/", 9900)],
)
def test_endpoint_url_gets_a_scheme_and_loses_its_port(tmp_path, url, port):
    path = _write(tmp_path, f"endpoint:\n  url: {url}\n")

    endpoint = load_agent_config(path).endpoint

    assert (endpoint.url, endpoint.port) == ("http://localhost", port)


def test_explicit_default_port_conflicting_with_url_fails(tmp_path):
    text = "endpoint:\n  url: localhost:9300\n  port: 9900\n"

    with pytest.raises(ValidationError, match="Conflicting ports"):
        load_agent_config(_write(tmp_path, text))


def test_unknown_privacy_level_fails(tmp_path):
    with pytest.raises(ValidationError):
        load_agent_config(_write(tmp_path, "telemetry:\n  privacy: secret\n"))
