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
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    # Click "📦 Track ORD-1001" quick demo button in sidebar.
    track_btn = next(b for b in at.sidebar.button if "Track ORD-1001" in b.label)
    track_btn.click().run()
    assert not at.exception

    chat_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("ORD-1001" in t for t in chat_texts)
    assert any("1Z999AA10123456784" in t for t in chat_texts)

    # Trigger HITL refund pause via "💸 Refund $75 (HITL)".
    refund_btn = next(b for b in at.sidebar.button if "Refund $75" in b.label)
    refund_btn.click().run()
    assert not at.exception
    assert len(at.warning) >= 1
    assert "Workflow Paused for Human Approval" in at.warning[0].value

    # Approve the pending refund directly in the HITL Approvals tab.
    approve_btn = next(b for b in at.button if "Approve / Apply Edit" in b.label)
    approve_btn.click().run()
    assert not at.exception
    updated_texts = [md.value for msg in at.chat_message for md in msg.markdown]
    assert any("$75.00" in t for t in updated_texts)
