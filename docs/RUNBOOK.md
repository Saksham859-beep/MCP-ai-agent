# Operations Runbook (`RUNBOOK.md`)

## 1. Starting & Stopping the Stack

```bash
cp .env.example .env
docker compose up --build -d
```

Verify readiness:
```bash
curl http://localhost:8000/healthz
curl http://localhost:8000/readyz
curl http://localhost:8001/health
```

## 2. Database Migrations & Seeding

The `api` container runs migrations and idempotent seeding automatically on startup:
```bash
uv run alembic upgrade head
uv run python -m scripts.seed_db
```

## 3. Handling Pending HITL Approvals

List pending approvals:
```bash
curl -H "X-API-Key: dev-approver-key" "http://localhost:8000/v1/approvals?status=pending"
```

Approve, edit, or reject:
```bash
curl -X POST -H "X-API-Key: dev-approver-key" -H "Content-Type: application/json" \
  -d '{"decision":"edit","edited_args":{"amount":40.0},"reason":"Partial credit"}' \
  "http://localhost:8000/v1/approvals/<APPROVAL_ID>/decision"
```

## 4. Crash & Restart Recovery

Because LangGraph state is persisted in `AsyncPostgresSaver` and `approval_requests` lives in PostgreSQL:
- If `shopease-api` crashes or is restarted (`docker compose restart api`) while an approval is `pending`, no workflow state is lost.
- Once the API restarts, calling `POST /v1/approvals/{id}/decision` resumes the exact thread from the persisted checkpoint.

## 5. Troubleshooting

- **`/readyz` returns 503 (`MCP server not ready`)**:
  - Check `docker compose logs mcp-server`. Verify `MCP_BEARER_TOKEN` matches in both `api` and `mcp-server`.
- **`APPROVAL_REQUIRED` policy block in `audit_logs`**:
  - Indicates a sensitive tool call reached `tool_executor` without a valid unconsumed `approved`/`edited` record. Inspect `GET /v1/audit` for `correlation_id` and `thread_id`.
- **High escalation rate**:
  - Check `GET /v1/audit/metrics` for `tool_error_rate` and `tool_latency_p95_ms` to determine whether upstream MCP errors or step limits triggered escalations.
