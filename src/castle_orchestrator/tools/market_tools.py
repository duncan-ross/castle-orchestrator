"""Tool registry connecting TaskWorkers to Massive market data and peer workers."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from castle_orchestrator.events import EventBus
from castle_orchestrator.providers.base import MarketDataClient, ToolSpec
from castle_orchestrator.tools.single_flight import SingleFlightCache

_DETAILS_TTL_SECONDS = 86_400.0
_PREV_CLOSE_TTL_SECONDS = 3_600.0
_DAILY_BARS_TTL_SECONDS = 3_600.0
_NEWS_TTL_SECONDS = 120.0
_PEER_QUERY_TTL_SECONDS = 300.0

_MIN_DAYS = 2
_MAX_DAYS = 365
_MIN_NEWS_LIMIT = 1
_MAX_NEWS_LIMIT = 10


class PeerQueryProvider(Protocol):
    """Minimal interface for querying a completed warm peer TaskWorker."""

    def get_completed_peer_revision(self, chat_id: str, peer_task_id: str) -> int | None: ...

    async def query_peer(
        self,
        chat_id: str,
        peer_task_id: str,
        question: str,
        *,
        requester_task_id: str | None = None,
    ) -> dict[str, Any]: ...


def _require_non_empty_str(arguments: dict[str, Any], key: str) -> str:
    raw = arguments.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"Missing or empty required string argument '{key}'")
    return raw.strip()


def _parse_clamped_int(
    arguments: dict[str, Any],
    key: str,
    *,
    default: int,
    low: int,
    high: int,
) -> int:
    raw = arguments.get(key, default)
    if isinstance(raw, bool):
        raise ValueError(f"Argument '{key}' must be an integer, got boolean")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Argument '{key}' must be an integer, got {raw!r}") from exc
    return max(low, min(val, high))


class ToolRegistry:
    """Executes market data and swarm peer-query tools with single-flight coalescing."""

    def __init__(
        self,
        market_client: MarketDataClient,
        cache: SingleFlightCache,
        event_bus: EventBus,
        peer_directory: PeerQueryProvider | None = None,
        *,
        tool_timeout_seconds: float = 10.0,
        max_market_concurrency: int = 4,
    ) -> None:
        self._market = market_client
        self._cache = cache
        self._events = event_bus
        self._peers = peer_directory
        self._tool_timeout = tool_timeout_seconds
        self._market_sem = asyncio.Semaphore(max(1, max_market_concurrency))
        self._handlers: dict[
            str,
            Callable[[dict[str, Any], str, str], Awaitable[tuple[dict[str, Any], str]]],
        ] = {
            "get_ticker_details": self._handle_ticker_details,
            "get_prev_close": self._handle_prev_close,
            "get_daily_bars": self._handle_daily_bars,
            "get_news": self._handle_news,
            "query_peer_worker": self._handle_peer_query,
        }

    def tool_specs(self) -> list[ToolSpec]:
        """Return tool schemas exposed to TaskWorkers."""
        specs = [
            ToolSpec(
                name="get_ticker_details",
                description="Fetch company metadata, exchange, and market cap for a stock ticker.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Stock symbol, e.g. NVDA"}
                    },
                    "required": ["ticker"],
                },
            ),
            ToolSpec(
                name="get_prev_close",
                description="Fetch previous session OHLCV, VWAP, and close price for a stock ticker.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Stock symbol, e.g. AAPL"}
                    },
                    "required": ["ticker"],
                },
            ),
            ToolSpec(
                name="get_daily_bars",
                description="Fetch recent daily return and annualized realized volatility stats for a ticker.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Stock symbol, e.g. NVDA"},
                        "days": {
                            "type": "integer",
                            "default": 30,
                            "minimum": _MIN_DAYS,
                            "maximum": _MAX_DAYS,
                            "description": "Trading days window (clamped to 2..365)",
                        },
                    },
                    "required": ["ticker"],
                },
            ),
            ToolSpec(
                name="get_news",
                description="Fetch recent market news headlines for a stock ticker.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "ticker": {"type": "string", "description": "Stock symbol, e.g. TSLA"},
                        "limit": {
                            "type": "integer",
                            "default": 5,
                            "minimum": _MIN_NEWS_LIMIT,
                            "maximum": _MAX_NEWS_LIMIT,
                        },
                    },
                    "required": ["ticker"],
                },
            ),
        ]
        if self._peers is not None:
            specs.append(
                ToolSpec(
                    name="query_peer_worker",
                    description=(
                        "Ask a COMPLETED peer TaskWorker in this chat about derived synthesis, "
                        "comparisons, or reasoning it already produced. Do NOT use this just for "
                        "raw prices/bars/news, which are already cached at ~0ms by market tools."
                    ),
                    input_schema={
                        "type": "object",
                        "properties": {
                            "peer_task_id": {"type": "string"},
                            "question": {"type": "string"},
                        },
                        "required": ["peer_task_id", "question"],
                    },
                )
            )
        return specs

    async def _call_market_bounded(
        self,
        coro_factory: Callable[[], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        async with self._market_sem:
            async with asyncio.timeout(self._tool_timeout):
                return await coro_factory()

    async def _handle_ticker_details(
        self, arguments: dict[str, Any], _chat_id: str, _requester_task_id: str
    ) -> tuple[dict[str, Any], str]:
        ticker = _require_non_empty_str(arguments, "ticker").upper()
        return await self._cache.get_or_fetch(
            f"details:{ticker}",
            lambda: self._call_market_bounded(lambda: self._market.get_ticker_details(ticker)),
            ttl_seconds=_DETAILS_TTL_SECONDS,
        )

    async def _handle_prev_close(
        self, arguments: dict[str, Any], _chat_id: str, _requester_task_id: str
    ) -> tuple[dict[str, Any], str]:
        ticker = _require_non_empty_str(arguments, "ticker").upper()
        return await self._cache.get_or_fetch(
            f"prev_close:{ticker}",
            lambda: self._call_market_bounded(lambda: self._market.get_prev_close(ticker)),
            ttl_seconds=_PREV_CLOSE_TTL_SECONDS,
        )

    async def _handle_daily_bars(
        self, arguments: dict[str, Any], _chat_id: str, _requester_task_id: str
    ) -> tuple[dict[str, Any], str]:
        ticker = _require_non_empty_str(arguments, "ticker").upper()
        days = _parse_clamped_int(
            arguments, "days", default=30, low=_MIN_DAYS, high=_MAX_DAYS
        )
        return await self._cache.get_or_fetch(
            f"daily_bars:{ticker}:{days}",
            lambda: self._call_market_bounded(
                lambda: self._market.get_daily_bars(ticker, days=days)
            ),
            ttl_seconds=_DAILY_BARS_TTL_SECONDS,
        )

    async def _handle_news(
        self, arguments: dict[str, Any], _chat_id: str, _requester_task_id: str
    ) -> tuple[dict[str, Any], str]:
        ticker = _require_non_empty_str(arguments, "ticker").upper()
        limit = _parse_clamped_int(
            arguments, "limit", default=5, low=_MIN_NEWS_LIMIT, high=_MAX_NEWS_LIMIT
        )
        return await self._cache.get_or_fetch(
            f"news:{ticker}:{limit}",
            lambda: self._call_market_bounded(lambda: self._market.get_news(ticker, limit=limit)),
            ttl_seconds=_NEWS_TTL_SECONDS,
        )

    async def _handle_peer_query(
        self, arguments: dict[str, Any], chat_id: str, requester_task_id: str
    ) -> tuple[dict[str, Any], str]:
        if self._peers is None:
            return {"error": "PeerContextDirectory is not configured"}, "direct"

        peer_task_id = _require_non_empty_str(arguments, "peer_task_id")
        question = _require_non_empty_str(arguments, "question")
        if peer_task_id == requester_task_id:
            return {"error": "Cannot query self as peer"}, "direct"

        peer_rev = self._peers.get_completed_peer_revision(chat_id, peer_task_id)
        if peer_rev is None:
            return await self._peers.query_peer(
                chat_id,
                peer_task_id,
                question,
                requester_task_id=requester_task_id,
            ), "peer"

        q_hash = hashlib.sha256(" ".join(question.lower().split()).encode("utf-8")).hexdigest()[:16]
        cache_key = f"peer:{chat_id}:{peer_task_id}:rev{peer_rev}:{q_hash}"

        async def _fetch_peer() -> dict[str, Any]:
            assert self._peers is not None
            async with asyncio.timeout(self._tool_timeout):
                return await self._peers.query_peer(
                    chat_id,
                    peer_task_id,
                    question,
                    requester_task_id=requester_task_id,
                )

        result, sf_source = await self._cache.get_or_fetch(
            cache_key,
            _fetch_peer,
            ttl_seconds=_PEER_QUERY_TTL_SECONDS,
        )
        return result, f"peer:{sf_source}"

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        chat_id: str,
        requester_task_id: str,
        revision: int,
    ) -> dict[str, Any]:
        """Execute a named tool with telemetry and single-flight deduplication."""
        started = time.monotonic()
        self._events.emit(
            "tool_call_started",
            chat_id,
            task_id=requester_task_id,
            revision=revision,
            payload={"tool": name, "arguments": arguments},
        )

        handler = self._handlers.get(name)
        if handler is None:
            err = f"Unknown tool: {name}"
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            self._events.emit(
                "tool_call_failed",
                chat_id,
                task_id=requester_task_id,
                revision=revision,
                payload={"tool": name, "error": err, "elapsed_ms": elapsed_ms},
            )
            return {"error": err}

        try:
            result, source = await handler(arguments, chat_id, requester_task_id)
        except Exception as exc:  # noqa: BLE001 - surface clean tool error to LLM
            elapsed_ms = round((time.monotonic() - started) * 1000, 1)
            self._events.emit(
                "tool_call_failed",
                chat_id,
                task_id=requester_task_id,
                revision=revision,
                payload={"tool": name, "error": str(exc), "elapsed_ms": elapsed_ms},
            )
            return {"error": str(exc)}

        elapsed_ms = round((time.monotonic() - started) * 1000, 1)
        if isinstance(result, dict) and "error" in result:
            self._events.emit(
                "tool_call_failed",
                chat_id,
                task_id=requester_task_id,
                revision=revision,
                payload={
                    "tool": name,
                    "source": source,
                    "error": str(result["error"]),
                    "elapsed_ms": elapsed_ms,
                },
            )
            return result

        self._events.emit(
            "tool_call_completed",
            chat_id,
            task_id=requester_task_id,
            revision=revision,
            payload={"tool": name, "source": source, "elapsed_ms": elapsed_ms},
        )
        return result
