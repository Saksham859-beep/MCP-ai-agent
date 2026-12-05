# Build Plan: MCP-Powered Customer Support Agent (ShopEase)

## Overview
Production-ready customer-support agent system where a LangGraph state-machine agent ("Aria") resolves ShopEase support requests by calling tools, reading policy/KB resources, and using prompt templates exposed by a custom FastMCP server. Sensitive operations (`issue_refund`, `cancel_order`, `update_shipping_address`) require explicit human approval via LangGraph `interrupt()` backed by a PostgreSQL checkpointer and verified in code inside `tool_executor` prior to execution.

## Phased Delivery Plan

| Phase | Scope | Verification & Exit Criteria |
|---|---|---|
| **0. Plan & Design** | Architecture plan, PostgreSQL schema, `DECISIONS.md` | Files reviewed and committed |
| **1. Scaffold & Docker** | `pyproject.toml` (pinned latest stable deps via `uv`), `.env.example`, `.gitignore`, `src/core/config.py`, `docker-compose.yml` (Postgres 16, MCP, API, Streamlit UI), `Dockerfile.*`, Alembic setup | `uv sync`, `ruff`, `mypy`, `docker compose config` pass |
| **2. MCP Server** | FastMCP server (streamable HTTP + stdio, bearer token auth), 9 tools with Pydantic schemas, annotations, structured `{code, message, retryable}` errors, server-side ownership/state/amount validation, idempotency keys, 3 resources, 2 prompts | Unit & integration tests against MCP server pass (`ruff`, `mypy`, `pytest`) |
| **3. MCP Client** | Async MCP client wrapper (`langchain-mcp-adapters` + `mcp` SDK), tool/resource/prompt discovery, LangGraph tool wrapping, timeouts & exponential-backoff retries (max 3) | Discovery, timeout, retry, and error-normalization tests pass |
| **4. LangGraph Agent** | `AgentState`, 8 nodes (`ingest`, `classify_intent`, `agent`, `policy_gate`, `human_approval`, `tool_executor`, `escalate`, `finalize`), `policy_gate` risk classifier, Postgres checkpointer HITL (`interrupt`/`Command(resume=...)`), code-level approval enforcement inside `tool_executor`, max 8 step limit, prompt-injection delimiters | Unit tests with fake MCP + mocked LLM: happy paths, HITL approve/edit/reject, code-level bypass prevention, restart resume, injection resistance, 3-retry escalation |
| **5. FastAPI Gateway** | `POST /v1/threads/{thread_id}/messages` (SSE streaming), `GET /v1/approvals`, `POST /v1/approvals/{id}/decision`, `GET /v1/audit`, `GET /healthz`, `GET /readyz`, JWT + API key auth, sliding-window rate limiting | FastAPI async tests (`httpx.AsyncClient`) pass for auth, rate limits, SSE, approvals, readiness |
| **6. Observability & Audit** | LangSmith tracing tags (`thread_id`, hashed `customer_id`, `env`), OpenTelemetry spans (FastAPI + MCP client), structured JSON logs with correlation IDs, PII redaction, append-only `audit_logs` table (enforced via DB trigger) | Redaction tests, OTel span tests, append-only audit log tests pass |
| **7. Evals & CI** | `tests/evals/dataset.jsonl` (36 scenarios: happy path, edge, adversarial), `tests/evals/test_evals.py` scoring task success, tool correctness, 100% approval compliance, injection resistance, retry/fallback; `.github/workflows/ci.yml` | Full pytest + eval suite + ruff + mypy green |
| **8. Docs, UI, Demo & Package** | Advanced Streamlit UI (Customer Chat + Live SSE + HITL Approval Queue + Audit Explorer + Metrics), `README.md`, `ARCHITECTURE.md`, `RUNBOOK.md`, `scripts/demo.py`, end-to-end verification, `.zip` archive | End-to-end demo & tests verified; zip deliverable created |
