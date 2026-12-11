from opentelemetry.trace import SpanKind

from . import attributes
from .config import ExporterSpec, TelemetryConfig
from .privacy import (
    TelemetryPrivacy,
    TelemetryPrivacyLevel,
    parse_privacy,
    resolve_privacy,
)
from .setup import (
    extract_context,
    get_tracer,
    init_telemetry,
    inject_context,
    is_enabled,
    mark_span_error,
    setup_telemetry,
    shutdown_telemetry,
)

__all__ = [
    "ExporterSpec",
    "SpanKind",
    "TelemetryConfig",
    "TelemetryPrivacy",
    "TelemetryPrivacyLevel",
    "attributes",
    "extract_context",
    "get_tracer",
    "init_telemetry",
    "inject_context",
    "is_enabled",
    "mark_span_error",
    "parse_privacy",
    "resolve_privacy",
    "setup_telemetry",
    "shutdown_telemetry",
]
