"""Application configuration loaded from environment variables."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings with safe defaults for local development."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: str = "development"
    app_name: str = "mcp-support-agent"
    log_level: str = "INFO"

    # Database
    database_url: str = "postgresql+asyncpg://support:support@localhost:5432/support_db"
    checkpointer_database_url: str = "postgresql://support:support@localhost:5432/support_db"

    # MCP Server
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_server_host: str = "0.0.0.0"
    mcp_server_port: int = 8001
    mcp_bearer_token: SecretStr = SecretStr("change-me-mcp-bearer-token")
    mcp_request_timeout_seconds: float = 10.0
    mcp_max_retries: int = 3
    mcp_retry_base_delay_seconds: float = 0.2

    # FastAPI Security
    jwt_secret: SecretStr = SecretStr("change-me-super-secret-jwt-key-at-least-32-chars")
    jwt_algorithm: str = "HS256"
    api_keys_json: str = (
        '{"dev-customer-key":{"sub":"cust_101","role":"customer","customer_id":"cust_101"},'
        '"dev-approver-key":{"sub":"admin_1","role":"approver","customer_id":null}}'
    )
    rate_limit_per_minute: int = 60

    # LLM
    llm_provider: str = "auto"
    google_api_key: SecretStr = SecretStr("")
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = 0.0

    # LangSmith
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr = SecretStr("")
    langsmith_project: str = "mcp-support-agent"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # OpenTelemetry
    otel_enabled: bool = True
    otel_service_name: str = "mcp-support-agent"
    otel_exporter_otlp_endpoint: str = ""
    otel_exporter_otlp_headers: SecretStr = SecretStr("")

    # Policy & Guardrails
    max_agent_steps: int = Field(default=8, ge=1, le=20)
    high_value_refund_threshold: float = 100.0
    approval_ttl_minutes: int = 60

    # UI
    api_base_url: str = "http://localhost:8000"

    def parsed_api_keys(self) -> dict[str, dict[str, Any]]:
        """Parse JSON-encoded API key registry."""
        raw = json.loads(self.api_keys_json)
        if not isinstance(raw, dict):
            raise ValueError("API_KEYS_JSON must be a JSON object")
        return {str(k): dict(v) for k, v in raw.items()}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
