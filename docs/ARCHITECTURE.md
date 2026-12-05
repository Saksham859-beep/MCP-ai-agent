# System Architecture (`ARCHITECTURE.md`)

## 1. End-to-End Topology

```
Customer / Approver ──► Streamlit UI (:8501)
                              │
                              ▼
                     FastAPI Gateway (:8000)
                     ├─ Auth: HS256 JWT / X-API-Key
                     ├─ Sliding-Window Rate Limiter
                     ├─ SSE Streaming (/v1/threads/{id}/messages)
                     └─ HITL Approvals (/v1/approvals/{id}/decision)
                              │
                              ▼
                    LangGraph Workflow (Aria)
                     ├─ Checkpointer: Postgres AsyncPostgresSaver
                     ├─ Observability: LangSmith + OpenTelemetry + JSON Logs
                     └─ Audit Log: Append-Only Postgres table
                              │
                              ▼
                   Async MCP Client (SupportMCPClient)
                   (timeouts + max 3 exponential-backoff retries)
                              │ Streamable HTTP + Bearer Token (or stdio)
                              ▼
                    FastMCP Server (:8001/mcp)
                     ├─ 9 Tools (Pydantic schemas, annotations, idempotency)
                     ├─ 3 Policy & FAQ Resources
                     └─ 2 Prompt Templates
                              │
                              ▼
                   PostgreSQL 16 (Business Data + Checkpoints + Audit)
```

## 2. LangGraph 8-Node Workflow

```
START ──► ingest ──► classify_intent ──► agent
                                           │
            ┌──────────────────────────────┼──────────────────────────────┐
            │ (tool call)                  │ (step >= 8 or 2+ failures)   │ (final text)
            ▼                              ▼                              ▼
       policy_gate                     escalate                       finalize ──► END
            │                              ▲
   ┌────────┴────────┐                     │ (persistent error / block)
   │ (low risk)      │ (medium/high)       │
   ▼                 ▼                     │
tool_executor ◄── human_approval (interrupt/Command)
   │                 │ (rejected)
   └─────────────────┴──► agent
```

## 3. Defense-in-Depth Security Controls

1. **Tool Allowlist & Customer Identity Binding (`policy_gate`)**:
   - Only tools in `ALLOWED_TOOLS` can execute.
   - `customer_id` is overwritten in code with the authenticated caller's `customer_id` so the LLM can never spoof another customer.
2. **Code-Level Approval Gate (`tool_executor`)**:
   - Tool annotations (`readOnlyHint`, `destructiveHint`) are treated strictly as advisory hints.
   - Before invoking `issue_refund`, `cancel_order`, or `update_shipping_address`, `tool_executor` calls `verify_and_consume_approval()`, verifying an unconsumed `approval_requests` row in Postgres with `status in ('approved', 'edited')`, matching `thread_id`, `tool_name`, and exact approved arguments.
   - Upon verification, the record transitions atomically to `consumed` to prevent replay.
3. **Untrusted Data Isolation**:
   - Customer utterances (`<untrusted_customer_message>`) and MCP tool responses (`<untrusted_tool_output>`) are wrapped in delimiters and separated from `SYSTEM_PROMPT`.
4. **Server-Side Validation & Idempotency (`SupportDataService`)**:
   - Enforces ownership (`FORBIDDEN`), order state (`INVALID_STATE`), refund ceiling (`INVALID_AMOUNT`), and `idempotency_keys` SHA-256 verification.
5. **Immutable Audit Trail**:
   - Every tool call, approval request/decision, policy block, and escalation writes a PII-redacted record to `audit_logs` protected by a PostgreSQL `BEFORE UPDATE OR DELETE` trigger.
