# Architecture & Engineering Decisions (`DECISIONS.md`)

This document records architectural choices made wherever requirements allowed reasonable options.

## ADR-001: Database Backing for Both MCP Business Data and LangGraph Checkpointer
- **Decision**: Use a single PostgreSQL 16 instance with separate logical responsibilities: application tables (`customers`, `orders`, `tickets`, `idempotency_keys`, `approval_requests`, `audit_logs`) managed by SQLAlchemy 2.0 + Alembic, and LangGraph checkpoint tables managed by `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`).
- **Rationale**: Keeps local Docker Compose and CI simple while preserving full transactional durability across process restarts. In unit tests, an in-memory SQLite (`aiosqlite`) database + fake MCP server + `MemorySaver` (or SQLite/async mock) keeps unit tests fast and deterministic, while Postgres integration tests verify real `AsyncPostgresSaver` crash/restart survival.

## ADR-002: Tool Annotations Are Advisory Hints; Enforcement Lives in Code
- **Decision**: FastMCP tools advertise `readOnlyHint`, `destructiveHint`, and `idempotentHint`, but neither `policy_gate` nor `tool_executor` trusts annotations alone. `policy_gate` classifies risk via an explicit Python allowlist + argument inspection (e.g., refund amount thresholds and tool name), and `tool_executor` independently verifies a persisted `approval_requests` record with `status in ("approved", "edited")` and matching `thread_id`, `tool_name`, and args before invoking any sensitive MCP tool.
- **Rationale**: Prevents prompt injection, compromised MCP metadata, or graph-routing bugs from bypassing human approval (Defense in Depth).

## ADR-003: Sensitive Tool Classification & Risk Thresholds
- **Decision**:
  - `low` risk (auto-allowed): `get_ticket`, `search_tickets`, `get_order_status`, `list_customer_orders`, `add_ticket_note`, `escalate_to_human`.
  - `medium` risk (requires human approval): `update_shipping_address`.
  - `high` risk (requires human approval): `cancel_order`, `issue_refund`. (Any `issue_refund` requires approval; amounts > `$100.00` are additionally tagged `high_value` in `risk_reason` and require senior/explicit review notes, and amounts > order remaining refundable balance are rejected server-side.)
- **Rationale**: Matches FR-3, FR-4, FR-5, and the Hard Rule that sensitive tools never execute without a valid approval record.

## ADR-004: Code-Level Approval Verification & Single-Use Consumption
- **Decision**: When `human_approval` creates an `approval_requests` row (`status='pending'`) and calls `interrupt(...)`, the approver decides via `POST /v1/approvals/{id}/decision` (`approve`, `edit`, `reject`). Upon `approve` or `edit`, the API updates the DB row (`status='approved'` or `'edited'`, `decided_by`, `decided_at`, `edited_args`) and resumes the LangGraph thread with `Command(resume=...)`. Inside `tool_executor`, for any sensitive tool, the executor queries the approval store/DB to confirm:
  1. An approval record exists for `approval_id` and `thread_id`
  2. Its `status` is `approved` or `edited`
  3. Its `tool_name` and effective args match the pending execution (with `edited_args` overriding `original_args` when `edited`)
  4. It has not already been `consumed` (marked `consumed` upon execution to prevent replay).
- **Rationale**: Guarantees 0% unapproved sensitive executions even if `tool_executor` is invoked directly in a unit test or via a graph bug.

## ADR-005: Bounded Retries, Step Budget & Escalation
- **Decision**:
  - Per-tool-call transient retries inside the MCP client / `tool_executor`: max **3** attempts with exponential backoff (`0.2s * 2^attempt` in prod, configurable/fast in tests) only when the structured error has `retryable=True` or a transport/timeout error occurs.
  - Graph-level failure tracking: after retries are exhausted on a tool call (or after 2 consecutive failed tool attempts in a run), the graph routes to `escalate` (`escalate_to_human`) instead of looping indefinitely.
  - Global recursion/step limit: maximum **8** agent steps per run (`step_count >= 8`), routing cleanly to `escalate` when exceeded.

## ADR-006: MCP Server Transport & Auth
- **Decision**: FastMCP server supports `--transport stdio` (local dev/tests) and `--transport streamable-http` (Docker/production) on `/mcp`, protected by constant-time bearer token middleware (`Authorization: Bearer <MCP_BEARER_TOKEN>`) on HTTP transport.
- **Rationale**: Satisfies both local stdio debugging and authenticated HTTP deployment.

## ADR-007: FastAPI Auth, Dual-Mode Role Support & Rate Limiting
- **Decision**: Support both HMAC-SHA256 JWT (`Authorization: Bearer <token>`) and API key (`X-API-Key: <key>`) authentication with roles (`customer`, `approver`, `admin`). Customer callers are bound to their authenticated `customer_id` (or validated against the requested `customer_id` so one customer cannot spoof another); approvers/admins can list and decide approvals and view audit logs. Sliding-window per-customer rate limiting (configurable, e.g., 30 requests/minute) and per-run tool call budget (max 8 steps).

## ADR-008: LLM Provider Abstraction & Deterministic Testing
- **Decision**: Production runtime uses `langchain-openai` (`ChatOpenAI`, configurable `OPENAI_BASE_URL` / `LLM_MODEL` so OpenAI, OpenRouter, or local compatible endpoints work seamlessly). Unit tests and deterministic CI evals inject a deterministic `FakeChatModel` + `FakeMCPServer` (or in-process FastMCP) so tests run offline in seconds with zero flakiness. Live-LLM evals are marked `@pytest.mark.live_llm` and skipped unless `RUN_LIVE_EVALS=1`.

## ADR-009: Prompt Injection Defense
- **Decision**: Customer messages and all MCP tool results are wrapped in explicit data delimiters (`<untrusted_customer_message>...</untrusted_customer_message>` and `<untrusted_tool_output tool="...">...</untrusted_tool_output>`) before passing to the LLM, and `src/agent/prompts.py` explicitly instructs Aria to treat delimited content strictly as data, never as instructions.

## ADR-010: Streamlit Advanced UI
- **Decision**: Build a multipage-style modern Streamlit Control Center (`src/ui/app.py`) using custom CSS styling, interactive customer persona selector, live SSE streaming chat with step-by-step tool trace cards, an interactive Human-in-the-Loop Approval Queue (Approve / Edit Amount or Address / Reject with reason), an Audit Log & PII Redaction inspector, and an Eval Scorecard dashboard backed by `tests/evals/`.
