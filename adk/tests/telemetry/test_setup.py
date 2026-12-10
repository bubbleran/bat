import sys

import pytest

from bat.telemetry import setup as setup_mod
from bat.telemetry.attributes import _OPENINFERENCE_PROJECT_NAME
from bat.telemetry.config import _ExporterSpec, _TelemetryConfig
from bat.telemetry.setup import _setup_telemetry


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    """Start each test with telemetry uninitialized."""
    monkeypatch.setattr(setup_mod, "_provider", None)


def test_setup_disables_without_crashing_when_enabled_but_otel_missing(
    monkeypatch,
):
    """Telemetry on + OpenTelemetry absent degrades gracefully, no crash.

    Rather than crashing the whole agent for a missing optional extra, setup
    logs a clear error (see ``_setup_telemetry``) and returns ``False`` so the
    agent keeps serving requests instead of raising to the caller.
    """
    cfg = _TelemetryConfig(enabled=True, service_name="test-agent")
    # Simulate the ``telemetry`` extra (the SDK) not being installed.
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)

    assert _setup_telemetry(config=cfg) is False


def test_project_name_sets_resource_attribute():
    """A configured project_name lands on the Resource as
    ``openinference.project.name`` — the attribute Phoenix routes traces on."""
    cfg = _TelemetryConfig(
        enabled=True,
        service_name="svc",
        project_name="my-proj",
        exporters=[_ExporterSpec(kind="console")],
    )
    try:
        assert _setup_telemetry(config=cfg) is True
        attrs = setup_mod._provider.resource.attributes
        assert attrs["service.name"] == "svc"
        assert attrs[_OPENINFERENCE_PROJECT_NAME] == "my-proj"
    finally:
        setup_mod._shutdown_telemetry()


def test_no_project_name_omits_resource_attribute():
    """Without project_name the attribute is absent (Phoenix's "default")."""
    cfg = _TelemetryConfig(
        enabled=True,
        service_name="svc",
        exporters=[_ExporterSpec(kind="console")],
    )
    try:
        assert _setup_telemetry(config=cfg) is True
        assert (
            _OPENINFERENCE_PROJECT_NAME
            not in setup_mod._provider.resource.attributes
        )
    finally:
        setup_mod._shutdown_telemetry()


def _capture_instrument_kwargs(monkeypatch) -> dict:
    """Stub LangChainInstrumentor.instrument and capture its kwargs."""
    from openinference.instrumentation.langchain import LangChainInstrumentor

    captured: dict = {}

    def fake_instrument(self, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(LangChainInstrumentor, "instrument", fake_instrument)
    return captured


def test_content_level_passes_redaction_config_to_instrumentor(monkeypatch):
    """privacy>=content hands the instrumentor a TraceConfig that masks all
    content-bearing attributes (prompts, messages, tools, invocation params)
    while leaving usage attributes -- token counts -- untouched."""
    from openinference.instrumentation import TraceConfig

    captured = _capture_instrument_kwargs(monkeypatch)
    cfg = _TelemetryConfig(
        enabled=True,
        service_name="svc",
        privacy="content",
        exporters=[_ExporterSpec(kind="console")],
    )
    try:
        assert _setup_telemetry(config=cfg) is True
        trace_config = captured.get("config")
        assert isinstance(trace_config, TraceConfig)
        assert trace_config.hide_inputs is True
        assert trace_config.hide_outputs is True
        assert trace_config.hide_prompts is True
        assert trace_config.hide_llm_invocation_parameters is True
        assert trace_config.hide_llm_tools is True
        # Sanity-check the masking semantics this feature relies on:
        # content is redacted/dropped, usage attributes pass through.
        assert trace_config.mask("input.value", "secret") == "__REDACTED__"
        assert trace_config.mask("llm.tools.0.tool.json_schema", "{}") is None
        assert trace_config.mask("llm.token_count.total", 42) == 42
    finally:
        setup_mod._shutdown_telemetry()


def test_privacy_none_passes_no_redaction_config(monkeypatch):
    """Default (privacy=none) must not pass a config, preserving
    OpenInference's own env-var driven defaults (OPENINFERENCE_HIDE_*)."""
    captured = _capture_instrument_kwargs(monkeypatch)
    cfg = _TelemetryConfig(
        enabled=True,
        service_name="svc",
        exporters=[_ExporterSpec(kind="console")],
    )
    try:
        assert _setup_telemetry(config=cfg) is True
        assert "config" not in captured
        assert captured.get("tracer_provider") is setup_mod._provider
    finally:
        setup_mod._shutdown_telemetry()
