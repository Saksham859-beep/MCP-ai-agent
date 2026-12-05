"""FastAPI application dependency container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi import Request
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agent.demo_llm import DemoSupportChatModel
from src.agent.graph import AgentGraphDeps, build_support_graph
from src.agent.mcp_client import SupportMCPClient
from src.agent.policy import ALLOWED_TOOLS
from src.agent.state import AgentState
from src.api.rate_limit import SlidingWindowRateLimiter
from src.core.audit import AuditRepository
from src.core.config import Settings


@dataclass
class AppContainer:
    """Runtime dependencies held on app.state.container."""

    settings: Settings
    session_factory: async_sessionmaker[AsyncSession]
    audit_repo: AuditRepository
    mcp_client: SupportMCPClient
    graph: CompiledStateGraph[AgentState, None, AgentState, AgentState]
    rate_limiter: SlidingWindowRateLimiter


def describe_chat_model(settings: Settings) -> str:
    """Return human-readable label for the active LLM backend."""
    provider = settings.llm_provider.lower()
    g_key = settings.google_api_key.get_secret_value().strip()
    o_key = settings.openai_api_key.get_secret_value().strip()

    if provider == "demo":
        return "Offline Demo LLM"
    if provider in {"auto", "gemini"} and g_key and g_key != "your-google-gemini-api-key":
        return f"Gemini ({settings.llm_model})"
    if provider in {"auto", "openai"} and o_key and o_key != "sk-your-openai-api-key":
        return f"OpenAI ({settings.llm_model})"
    return "Offline Demo LLM"


def build_chat_model(settings: Settings) -> BaseChatModel:
    """Instantiate Gemini, OpenAI, or offline DemoSupportChatModel based on settings."""
    provider = settings.llm_provider.lower()
    g_key = settings.google_api_key.get_secret_value().strip()
    o_key = settings.openai_api_key.get_secret_value().strip()

    if provider == "demo":
        return DemoSupportChatModel()

    if provider in {"auto", "gemini"} and g_key and g_key != "your-google-gemini-api-key":
        model_name = settings.llm_model or "gemini-3.5-flash-lite"
        if model_name == "gpt-4o-mini":
            model_name = "gemini-3.5-flash-lite"
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=SecretStr(g_key),
        )

    if provider in {"auto", "openai"} and o_key and o_key != "sk-your-openai-api-key":
        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": SecretStr(o_key),
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        return ChatOpenAI(**kwargs)

    return DemoSupportChatModel()


async def build_app_container(
    *,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
    mcp_client: SupportMCPClient,
    checkpointer: BaseCheckpointSaver[Any],
    llm: BaseChatModel | None = None,
) -> AppContainer:
    """Assemble runtime graph, MCP tools, audit repo, and rate limiter."""
    audit_repo = AuditRepository(session_factory)
    tools = await mcp_client.build_langchain_tools(allowlist=set(ALLOWED_TOOLS))
    model = llm or build_chat_model(settings)
    graph = build_support_graph(
        AgentGraphDeps(
            llm=model,
            tools=tools,
            mcp_client=mcp_client,
            session_factory=session_factory,
            audit_repo=audit_repo,
            settings=settings,
        ),
        checkpointer=checkpointer,
    )
    return AppContainer(
        settings=settings,
        session_factory=session_factory,
        audit_repo=audit_repo,
        mcp_client=mcp_client,
        graph=graph,
        rate_limiter=SlidingWindowRateLimiter(max_requests=settings.rate_limit_per_minute),
    )


def get_container(request: Request) -> AppContainer:
    """FastAPI dependency returning the initialized AppContainer."""
    container: AppContainer = request.app.state.container
    return container
