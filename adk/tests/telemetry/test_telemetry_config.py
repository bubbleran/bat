"""Tests for ``TelemetryConfig`` resolution and defaults.

Telemetry is configured exclusively from ``config.yaml`` (the ``telemetry``
section); there is no env-var path.
"""

import pytest

from bat.config import TelemetryOutputConfig, TelemetrySettings
from bat.telemetry.config import (
    DEFAULT_COLLECTOR_ENDPOINT,
    DEFAULT_FILE_PATH,
    DEFAULT_SERVICE_NAME,
    TelemetryConfig,
)
from bat.telemetry.privacy import TelemetryPrivacy

_OTLP_ENDPOINT = DEFAULT_COLLECTOR_ENDPOINT + "/v1/traces"


def _config(settings, privacy=TelemetryPrivacy.NONE, default="Card"):
    return TelemetryConfig.from_telemetry_settings(settings, privacy, default)


def test_disabled_with_no_outputs():
    cfg = _config(TelemetrySettings())

    assert cfg.enabled is False
    assert cfg.service_name == "Card"
    assert cfg.exporters == []


def test_service_name_precedence():
    explicit = TelemetrySettings(service_name="explicit")

    assert _config(explicit).service_name == "explicit"
    assert _config(TelemetrySettings()).service_name == "Card"
    assert _config(TelemetrySettings(), default="").service_name == (
        DEFAULT_SERVICE_NAME
    )


def test_multiple_outputs_fan_out():
    settings = TelemetrySettings(
        output=[
            TelemetryOutputConfig(type="local", file_path="/tmp/s.jsonl"),
            TelemetryOutputConfig(
                type="remote", endpoint="http://phoenix:6006/"
            ),
            TelemetryOutputConfig(type="console"),
        ]
    )
    cfg = _config(settings)

    assert cfg.enabled is True
    assert [s.kind for s in cfg.exporters] == ["file", "otlp", "console"]
    assert cfg.exporters[0].file_path == "/tmp/s.jsonl"
    # Trailing slash stripped before the /v1/traces path is appended.
    assert cfg.exporters[1].traces_endpoint == "http://phoenix:6006/v1/traces"


def test_local_and_remote_defaults():
    settings = TelemetrySettings(
        output=[
            TelemetryOutputConfig(type="local"),
            TelemetryOutputConfig(type="remote"),
        ]
    )
    cfg = _config(settings)

    assert cfg.exporters[0].file_path == DEFAULT_FILE_PATH
    assert cfg.exporters[1].traces_endpoint == _OTLP_ENDPOINT


def test_project_name_and_privacy_pass_through():
    cfg = _config(
        TelemetrySettings(project_name="my-proj"), TelemetryPrivacy.CONTENT
    )

    assert cfg.project_name == "my-proj"
    assert cfg.privacy is TelemetryPrivacy.CONTENT


def test_deprecated_from_settings_still_reads_dicts():
    with pytest.warns(FutureWarning, match="from_telemetry_settings"):
        cfg = TelemetryConfig.from_settings(
            enabled=True,
            privacy="names",
            outputs=[{"type": "bogus"}, {"type": "local"}],
            default_service_name="Card",
        )

    # A typo'd type is dropped, not turned into a console exporter.
    assert [s.kind for s in cfg.exporters] == ["file"]
    assert cfg.privacy is TelemetryPrivacy.NAMES
