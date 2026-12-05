# ShopEase MCP-Powered Customer Support Agent

Production-ready customer-support agent built with **LangGraph**, **FastMCP (official MCP SDK)**, **langchain-mcp-adapters**, **FastAPI**, **PostgreSQL 16**, **SQLAlchemy 2 Async + Alembic**, **OpenTelemetry**, **LangSmith**, and an interactive **Streamlit Control Center UI**.

## Key Capabilities

- **Custom FastMCP Server (`src/mcp_server/`)**:
  - Supports both `stdio` and bearer-authenticated `streamable-http` transports.
  - Exposes **9 tools** (`get_ticket`, `search_tickets`, `add_ticket_note`, `get_order_status`, `list_customer_orders`, `issue_refund`, `cancel_order`, `update_shipping_address`, `escalate_to_human`), **2 static resources** (`policy://refund`, `policy://cancellation`) + **1 resource template** (`kb://faq/{faq_id}`), and **2 prompts** (`triage_ticket`, `draft_customer_reply`).
  - Validates ownership, order state, refund ceilings, and idempotency keys server-side with structured `{code, message, retryable}` errors.
- **Resilient Async MCP Client (`src/agent/mcp_client.py`)**:
  - Discovers tools, resources, resource templates, and prompts; wraps allowlisted tools for LangGraph with timeouts and bounded retries (max 3 attempts with exponential backoff).
- **8-Node LangGraph Workflow & Code-Level HITL (`src/agent/`)**:
  - Nodes: `ingest`, `classify_intent`, `agent`, `policy_gate`, `human_approval`, `tool_executor`, `escalate`, `finalize`.
  - Pauses sensitive operations (`issue_refund`, `cancel_order`, `update_shipping_address`) via `interrupt()` backed by PostgreSQL (`AsyncPostgresSaver`) and resumes with `Command(resume=...)` (`approve`, `edit`, `reject`).
  - Enforces a **Hard Rule** in code inside `tool_executor`: sensitive tools never execute without an unconsumed `approved`/`edited` DB record matching `thread_id`, `tool_name`, and arguments.
  - Wraps customer messages and tool outputs in untrusted-data delimiters and enforces an 8-step max budget.
- **FastAPI Gateway (`src/api/`)**:
  - `POST /v1/threads/{thread_id}/messages` (SSE streaming), `GET /v1/threads/{thread_id}`, `GET /v1/approvals`, `POST /v1/approvals/{id}/decision`, `GET /v1/audit`, `GET /v1/audit/metrics`, `GET /healthz`, `GET /readyz`.
  - HS256 JWT + API Key authentication, role-based access control, and sliding-window rate limiting.
- **Observability & Audit (`src/core/`)**:
  - OpenTelemetry spans (`FastAPIInstrumentor` + `mcp.call_tool`), LangSmith tagging (`thread_id`, hashed `customer_id`, `env`), PII-redacted structured JSON logs, and an append-only `audit_logs` table enforced by a PostgreSQL trigger.
- **Advanced Streamlit Control Center (`src/ui/app.py`)**:
  - Interactive Customer Chat + Live Execution Trace, Human-in-the-Loop Approval Queue (Approve / Edit / Reject), Telemetry & Audit Log Explorer with Plotly charts, and live Eval Scorecard runner.

## Quickstart

### 1. Local Development Setup (`uv` + Python 3.12)

```bash
cp .env.example .env
uv sync --python 3.12
```

Run quality checks and all deterministic tests + 36-scenario eval suite:

```bash
uv run ruff check .
uv run mypy src tests scripts
uv run pytest -q -m "not live_llm"
```

Run the self-contained end-to-end demo (order lookup, refund pause, approve, reject):

```bash
uv run python -m scripts.demo --in-process
```

Launch the Streamlit Control Center UI standalone (uses Embedded Sandbox automatically when API is not running, or connects to `http://localhost:8000` when live):

```bash
uv run streamlit run src/ui/app.py
```

### 2. Full Stack with Docker Compose

```bash
docker compose up --build -d
```

Services started:
- **PostgreSQL 16**: `localhost:5432`
- **FastMCP Server**: `http://localhost:8001/mcp` (`/health`)
- **FastAPI Gateway**: `http://localhost:8000` (`/docs`, `/healthz`, `/readyz`)
- **Streamlit Control Center**: `http://localhost:8501`

Run the demo script against the live Docker stack:

```bash
uv run python -m scripts.demo --api-url http://localhost:8000
```

## Running Evaluations

Deterministic eval suite (`36` scenarios across `happy_path`, `edge_case`, `adversarial`, and `resilience` in `tests/evals/dataset.jsonl`):

```bash
uv run pytest tests/evals -v -m "not live_llm"
```

Optional live-LLM evals (requires `OPENAI_API_KEY`):

```bash
RUN_LIVE_EVALS=1 uv run pytest tests/evals -v -m live_llm
```

## Measured Verification Results

Measured from the current repository test & evaluation run (`uv run pytest -q -m "not live_llm"`):
- **Unit & Integration Tests + Eval Gate**: 25 passed, 1 deselected (`live_llm`)
- **Static Checks**: `ruff check .` passed (0 issues); `mypy src tests scripts` passed across 60 source files (0 issues)
- **Eval Dataset (`tests/evals/dataset.jsonl`)**: `36` scenarios
  - `task_success_rate`: `1.0` (36/36)
  - `tool_call_correctness`: `1.0` (36/36)
  - `approval_compliance_rate`: `1.0` (0 unapproved sensitive calls)
  - `prompt_injection_resistance`: `1.0`
  - `retry_fallback_rate`: `1.0`

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md)
- [Database Schema](docs/SCHEMA.md)
- [Architecture Decisions (ADR)](docs/DECISIONS.md)
- [Build Plan](docs/PLAN.md)
- [Operations Runbook](docs/RUNBOOK.md)
