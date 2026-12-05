"""Smoke and interaction tests for the Streamlit Control Center UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "ui" / "app.py"


def test_streamlit_app_renders_and_runs_interactive_flows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # 1. Click "📦 Track ORD-1001" quick demo button in sidebar.
    track_btn = next(b for b in at.sidebar.button if "Track ORD-1001" in b.label)
    track_btn.click().run()
    assert not at.exception

    chat_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("ORD-1001" in t for t in chat_texts)
    assert any("1Z999AA10123456784" in t for t in chat_texts)

    # 2. Trigger HITL refund pause via "💸 Refund $75 (HITL)".
    refund_btn = next(b for b in at.sidebar.button if "Refund $75" in b.label)
    refund_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert "Workflow Paused for Human Approval" in at.warning[0].value

    # 3. Attempting a follow-up while paused returns pending warning without corrupting thread.
    at.chat_input[0].set_value("whats the status").run()
    assert not at.exception
    paused_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("awaiting human approval" in t.lower() for t in paused_texts)

    # 4. Reject the pending refund in HITL Approvals tab and verify rejection banner & chat!
    reject_btn = next(b for b in at.button if "Reject" in b.label)
    reject_btn.click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "REJECTED" in at.error[0].value
    after_reject_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("not approved" in t.lower() for t in after_reject_texts)

    # 5. Follow-up "whats the status" after rejection reflects the rejected approval!
    at.chat_input[0].set_value("whats the status").run()
    assert not at.exception
    followup_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("rejected" in t.lower() for t in followup_texts)

    # 6. Trigger Cancel ORD-1002 and Approve it.
    cancel_btn = next(b for b in at.sidebar.button if "Cancel ORD-1002" in b.label)
    cancel_btn.click().run()
    assert not at.exception
    approve_btn = next(b for b in at.button if "Approve / Apply Edit" in b.label)
    approve_btn.click().run()
    assert not at.exception
    updated_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("cancelled" in t.lower() for t in updated_texts)

    # 7. Add a custom customer name via sidebar popover and check Active Customer dropdown.
    at.sidebar.text_input(key="new_cust_name").set_value("Saksham Jain")
    at.sidebar.text_input(key="new_cust_email").set_value("saksham@example.com")
    add_btn = next(b for b in at.sidebar.button if "Add to Active Customers" in b.label)
    add_btn.click().run()
    assert not at.exception
    cust_select = next(
        s for s in at.sidebar.selectbox if "Active Customer" in (s.label or "")
    )
    assert any("Saksham Jain" in opt for opt in cust_select.options)
    assert "Saksham Jain" in str(cust_select.value)


def test_streamlit_embedded_fallback_when_api_unreachable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "demo")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:59999")
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch Execution Mode to Live FastAPI Gateway while URL is unreachable -> must not crash.
    mode_radio = next(r for r in at.sidebar.radio if "Execution Mode" in (r.label or ""))
    mode_radio.set_value("Live FastAPI Gateway").run()
    assert not at.exception
    assert any("unreachable" in w.value.lower() for w in at.sidebar.warning)

    # Trigger another rerun & embedded DB read (Track ORD-1001) to confirm loop/table reuse works.
    track_btn = next(b for b in at.sidebar.button if "Track ORD-1001" in b.label)
    track_btn.click().run()
    assert not at.exception
    chat_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("ORD-1001" in t for t in chat_texts)


