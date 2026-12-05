"""Phase 6 tests: PII redaction, structured JSON logging, OpenTelemetry spans, and audit log."""

from __future__ import annotations

import json
import logging

from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from src.agent.mcp_client import InProcessFastMCPBackend, SupportMCPClient
from src.core.audit import AuditRepository
from src.core.config import Settings
from src.core.logging import JsonFormatter, set_correlation_context
from src.core.pii import hash_customer_id, redact_text, redact_value
from src.core.telemetry import (
    compute_audit_metrics,
    configure_telemetry,
    current_trace_id_hex,
    get_tracer,
    normalize_otlp_traces_endpoint,
    parse_otlp_headers,
)
from src.mcp_server.server import create_mcp_server


def test_pii_redaction_and_json_logging() -> None:
    text = "Contact aarav.mehta@example.com or +1-555-0101 regarding order."
    redacted = redact_text(text)
    assert "aarav.mehta@example.com" not in redacted
    assert "555-0101" not in redacted
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted

    nested = redact_value(
        {
            "customer_id": "cust_101",
            "shipping_address": "742 Evergreen Terrace",
            "email": "user@test.com",
            "amount": 50.0,
        }
    )
    assert nested["shipping_address"] == "[REDACTED]"
    assert nested["email"] == "[REDACTED]"
    assert nested["amount"] == 50.0

    hashed = hash_customer_id("cust_101")
    assert hashed.startswith("cust_")
    assert "101" not in hashed

    set_correlation_context(correlation_id="corr-obs-1", thread_id="th-obs-1")
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="test.logger",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Customer email aarav@example.com updated shipping_address",
        args=(),
        exc_info=None,
    )
    record.shipping_address = "123 Secret Lane"
    rendered = json.loads(formatter.format(record))
    assert rendered["correlation_id"] == "corr-obs-1"
    assert rendered["thread_id"] == "th-obs-1"
    assert "aarav@example.com" not in rendered["message"]
    assert rendered["extra"]["shipping_address"] == "[REDACTED]"


async def test_otel_spans_and_audit_trace_id(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    exporter = InMemorySpanExporter()
    provider = configure_telemetry(settings=Settings(), exporter=exporter)
    tracer = get_tracer("test.tracer")

    mcp_server = create_mcp_server(session_factory=session_factory, enable_auth=False)
    mcp_client = SupportMCPClient(InProcessFastMCPBackend(mcp_server), retry_base_delay=0.0)
    audit_repo = AuditRepository(session_factory)

    with tracer.start_as_current_span("support.turn"):
        trace_id = current_trace_id_hex()
        assert trace_id is not None and len(trace_id) == 32
        result, _ = await mcp_client.call_tool(
            "get_order_status", {"order_id": "ORD-1001", "customer_id": "cust_101"}
        )
        assert result["ok"] is True
        await audit_repo.record_event(
            correlation_id="corr-trace-1",
            thread_id="th-trace-1",
            actor="agent",
            event_type="tool_call",
            tool_name="get_order_status",
            args={"order_id": "ORD-1001", "shipping_address": "742 Evergreen Terrace"},
            result=result,
            trace_id=trace_id,
            status="success",
            latency_ms=12.5,
        )

    provider.force_flush()
    spans = exporter.get_finished_spans()
    span_names = {s.name for s in spans}
    assert "support.turn" in span_names
    assert "mcp.call_tool" in span_names

    events = await audit_repo.list_events(thread_id="th-trace-1")
    assert len(events) == 1
    assert events[0]["trace_id"] == trace_id
    assert events[0]["args_redacted"]["shipping_address"] == "[REDACTED]"

    metrics = compute_audit_metrics(events)
    assert metrics["tool_calls"] == 1
    assert metrics["tool_error_rate"] == 0.0
    assert metrics["tool_latency_p95_ms"] == 12.5


def test_otlp_endpoint_normalization_and_headers() -> None:
    assert (
        normalize_otlp_traces_endpoint("https://otlp-gateway-prod-ap-south-1.grafana.net/otlp")
        == "https://otlp-gateway-prod-ap-south-1.grafana.net/otlp/v1/traces"
    )
    assert (
        normalize_otlp_traces_endpoint("http://localhost:4318/v1/traces")
        == "http://localhost:4318/v1/traces"
    )
    parsed = parse_otlp_headers("Authorization=Basic abc123==")
    assert parsed == {"Authorization": "Basic abc123=="}
