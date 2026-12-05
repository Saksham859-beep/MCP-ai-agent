# Database Schema (PostgreSQL 16)

All application tables live in PostgreSQL 16 and are managed via SQLAlchemy 2.0 (async) + Alembic. LangGraph checkpoint tables (`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `checkpoint_migrations`) are managed by `langgraph-checkpoint-postgres` (`AsyncPostgresSaver.setup()`).

## Entity Relationship Diagram

```
customers (1) ────< (N) orders
    │                   │
    │                   │ (optional)
    └───< (N) tickets <─┘

approval_requests (linked by thread_id, customer_id, ticket_id)
idempotency_keys  (keyed by idempotency_key + tool_name)
audit_logs        (append-only; protected by BEFORE UPDATE/DELETE trigger)
```

## Tables

### 1. `customers`
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `VARCHAR(64)` | PK | e.g. `cust_101` |
| `name` | `VARCHAR(255)` | NOT NULL | Customer display name |
| `email` | `VARCHAR(255)` | NOT NULL, UNIQUE | Redacted in logs/traces |
| `phone` | `VARCHAR(64)` | NULL | Redacted in logs/traces |
| `tier` | `VARCHAR(32)` | NOT NULL, DEFAULT `'standard'` | `standard`, `vip` |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

### 2. `orders`
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `VARCHAR(64)` | PK | e.g. `ORD-1001` |
| `customer_id` | `VARCHAR(64)` | FK -> `customers.id`, INDEX | Ownership validation |
| `status` | `VARCHAR(32)` | NOT NULL | `processing`, `packed`, `shipped`, `delivered`, `cancelled`, `refunded` |
| `total_amount` | `NUMERIC(10, 2)` | NOT NULL | Original order total |
| `refunded_amount` | `NUMERIC(10, 2)` | NOT NULL, DEFAULT `0.00` | Cumulative refunded amount |
| `currency` | `VARCHAR(3)` | NOT NULL, DEFAULT `'USD'` | ISO 4217 |
| `shipping_address` | `TEXT` | NOT NULL | Updatable only before dispatch |
| `tracking_number` | `VARCHAR(128)` | NULL | Set when shipped/delivered |
| `carrier` | `VARCHAR(64)` | NULL | e.g. `UPS`, `FedEx` |
| `items_json` | `JSONB` | NOT NULL, DEFAULT `'[]'` | Line items |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |
| `updated_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

### 3. `tickets`
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `VARCHAR(64)` | PK | e.g. `TKT-5001` |
| `customer_id` | `VARCHAR(64)` | FK -> `customers.id`, INDEX | Ownership validation |
| `order_id` | `VARCHAR(64)` | FK -> `orders.id`, NULL | Optional linked order |
| `subject` | `VARCHAR(500)` | NOT NULL | |
| `status` | `VARCHAR(32)` | NOT NULL, DEFAULT `'open'` | `open`, `pending_approval`, `escalated`, `resolved`, `closed` |
| `priority` | `VARCHAR(32)` | NOT NULL, DEFAULT `'medium'` | `low`, `medium`, `high`, `urgent` |
| `notes` | `JSONB` | NOT NULL, DEFAULT `'[]'` | List of `{id, author, content, created_at}` |
| `escalation_reason` | `TEXT` | NULL | Populated on human escalation |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |
| `updated_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

### 4. `idempotency_keys`
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `key` | `VARCHAR(128)` | PK | Client/agent-supplied idempotency key |
| `tool_name` | `VARCHAR(64)` | NOT NULL | `issue_refund`, `cancel_order`, `add_ticket_note` |
| `request_hash` | `VARCHAR(64)` | NOT NULL | SHA-256 of canonical args to detect key reuse with mismatched args |
| `response_json` | `JSONB` | NOT NULL | Cached tool response |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

### 5. `approval_requests`
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `VARCHAR(64)` | PK (UUID string) | Returned in interrupt payload & `/v1/approvals` |
| `thread_id` | `VARCHAR(128)` | NOT NULL, INDEX | LangGraph thread ID |
| `customer_id` | `VARCHAR(64)` | NOT NULL, INDEX | |
| `ticket_id` | `VARCHAR(64)` | NULL | |
| `tool_name` | `VARCHAR(64)` | NOT NULL | `issue_refund`, `cancel_order`, `update_shipping_address` |
| `risk_level` | `VARCHAR(16)` | NOT NULL | `medium` or `high` |
| `risk_reason` | `TEXT` | NOT NULL | Why `policy_gate` flagged this |
| `justification` | `TEXT` | NOT NULL | LLM justification for the action |
| `original_args` | `JSONB` | NOT NULL | Proposed arguments |
| `edited_args` | `JSONB` | NULL | Approver-modified arguments (if `edited`) |
| `idempotency_key` | `VARCHAR(128)` | NULL | Bound to this approval |
| `status` | `VARCHAR(32)` | NOT NULL, INDEX | `pending`, `approved`, `edited`, `rejected`, `expired`, `consumed` |
| `decided_by` | `VARCHAR(128)` | NULL | Approver identity from JWT/API key |
| `decision_reason` | `TEXT` | NULL | Optional note/rejection reason |
| `decided_at` | `TIMESTAMPTZ` | NULL | |
| `expires_at` | `TIMESTAMPTZ` | NULL | Approval TTL for reminder/escalation |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

### 6. `audit_logs` (Append-Only)
| Column | Type | Constraints | Notes |
|---|---|---|---|
| `id` | `BIGSERIAL` | PK | Monotonic sequence |
| `correlation_id` | `VARCHAR(128)` | NOT NULL, INDEX | Request/run correlation ID |
| `thread_id` | `VARCHAR(128)` | NOT NULL, INDEX | |
| `actor` | `VARCHAR(128)` | NOT NULL | `agent`, `approver:<id>`, `system` |
| `event_type` | `VARCHAR(64)` | NOT NULL | `tool_call`, `approval_requested`, `approval_decision`, `escalation`, `policy_block` |
| `tool_name` | `VARCHAR(64)` | NULL | |
| `args_redacted` | `JSONB` | NOT NULL, DEFAULT `'{}'` | PII-redacted args |
| `result_redacted` | `JSONB` | NULL | PII-redacted outcome/error |
| `approval_id` | `VARCHAR(64)` | NULL | Links sensitive tool execution to its approval record |
| `trace_id` | `VARCHAR(128)` | NULL | OpenTelemetry / LangSmith trace ID |
| `status` | `VARCHAR(32)` | NOT NULL | `success`, `error`, `blocked`, `pending` |
| `latency_ms` | `DOUBLE PRECISION` | NULL | Execution duration |
| `created_at` | `TIMESTAMPTZ` | NOT NULL, DEFAULT `now()` | |

**Immutability Enforcement**: A PostgreSQL trigger `prevent_audit_log_mutation` raises an exception on any `UPDATE` or `DELETE` against `audit_logs`.
