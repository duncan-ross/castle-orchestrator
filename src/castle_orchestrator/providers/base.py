"""Protocol interfaces for LLM and market data providers."""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field

from castle_orchestrator.models import ChatMessage, RouterDecision, TaskHandle


class ToolSpec(BaseModel):
    """Schema describing a callable tool exposed to a TaskWorker."""

    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    """A single tool invocation requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMTurnResponse(BaseModel):
    """Normalized response from one worker reasoning step."""

    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0


class LLMClient(Protocol):
    """Abstract interface for routing, worker reasoning, and peer-context Q&A."""

    async def route_message(
        self,
        message: ChatMessage,
        recent_messages: list[ChatMessage],
        active_handles: list[TaskHandle],
    ) -> RouterDecision: ...

    async def worker_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> LLMTurnResponse: ...

    async def answer_peer_query(
        self,
        system_prompt: str,
        worker_context: list[dict[str, Any]],
        question: str,
    ) -> str: ...


class MarketDataClient(Protocol):
    """Abstract interface for equity market data."""

    async def get_ticker_details(self, ticker: str) -> dict[str, Any]: ...

    async def get_prev_close(self, ticker: str) -> dict[str, Any]: ...

    async def get_daily_bars(self, ticker: str, days: int = 30) -> dict[str, Any]: ...

    async def get_news(self, ticker: str, limit: int = 5) -> dict[str, Any]: ...
