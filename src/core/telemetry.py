"""OpenTelemetry and LangSmith tracing configuration helpers."""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

from src.core.config import Settings


def configure_langsmith(settings: Settings) -> None:
    """Populate LangSmith environment variables when tracing is enabled."""
    if settings.langsmith_tracing and settings.langsmith_api_key.get_secret_value():
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint


def normalize_otlp_traces_endpoint(endpoint: str) -> str:
    """Ensure an OTLP/HTTP base URL includes the /v1/traces signal path."""
    cleaned = endpoint.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith("/v1/traces"):
        return cleaned
    return f"{cleaned}/v1/traces"


def parse_otlp_headers(raw_headers: str) -> dict[str, str]:
    """Parse comma-separated `Key=Value` OTLP headers string into a dict."""
    headers: dict[str, str] = {}
    for pair in raw_headers.split(","):
        pair = pair.strip()
        if "=" in pair:
            key, value = pair.split("=", 1)
            if key.strip():
                headers[key.strip()] = value.strip()
    return headers


def configure_telemetry(
    app: FastAPI | None = None,
    settings: Settings | None = None,
    *,
    exporter: SpanExporter | None = None,
) -> TracerProvider:
    """Configure OpenTelemetry TracerProvider and optionally instrument FastAPI."""
    service_name = settings.otel_service_name if settings else "mcp-support-agent"
    app_env = settings.app_env if settings else "development"
    resource = Resource.create(
        {"service.name": service_name, "deployment.environment": app_env}
    )

    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        provider = current
    else:
        provider = TracerProvider(resource=resource)
        trace.set_tracer_provider(provider)

    if exporter is not None:
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif settings and settings.otel_exporter_otlp_endpoint:
        endpoint = normalize_otlp_traces_endpoint(settings.otel_exporter_otlp_endpoint)
        headers = parse_otlp_headers(settings.otel_exporter_otlp_headers.get_secret_value())
        otlp = OTLPSpanExporter(endpoint=endpoint, headers=headers or None)
        provider.add_span_processor(BatchSpanProcessor(otlp))

    if app is not None:
        FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)

    return provider


def get_tracer(name: str = "mcp-support-agent") -> trace.Tracer:
    """Return an OpenTelemetry tracer."""
    return trace.get_tracer(name)


def current_trace_id_hex() -> str | None:
    """Return active 32-hex OTel trace_id if inside a sampled/valid span."""
    ctx = trace.get_current_span().get_span_context()
    if ctx and ctx.is_valid:
        return format(ctx.trace_id, "032x")
    return None


def compute_audit_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute operational metrics solely from observed audit_logs records."""
    tool_calls = [e for e in events if e.get("event_type") == "tool_call"]
    tool_errors = [e for e in tool_calls if e.get("status") != "success"]
    approvals_req = [e for e in events if e.get("event_type") == "approval_requested"]
    approvals_dec = [e for e in events if e.get("event_type") == "approval_decision"]
    escalations = [e for e in events if e.get("event_type") == "escalation"]
    blocks = [e for e in events if e.get("event_type") == "policy_block"]

    latencies = sorted(
        float(e["latency_ms"]) for e in tool_calls if e.get("latency_ms") is not None
    )
    p50 = latencies[len(latencies) // 2] if latencies else 0.0
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0

    approved_count = sum(
        1
        for d in approvals_dec
        if isinstance(d.get("result_redacted"), dict)
        and d["result_redacted"].get("decision") in {"approve", "edit"}
    )

    return {
        "total_events": len(events),
        "tool_calls": len(tool_calls),
        "tool_error_rate": round(len(tool_errors) / len(tool_calls), 4) if tool_calls else 0.0,
        "approvals_requested": len(approvals_req),
        "approvals_decided": len(approvals_dec),
        "approval_rate": (
            round(approved_count / len(approvals_dec), 4) if approvals_dec else 0.0
        ),
        "escalations": len(escalations),
        "policy_blocks": len(blocks),
        "tool_latency_p50_ms": round(p50, 2),
        "tool_latency_p95_ms": round(p95, 2),
    }
