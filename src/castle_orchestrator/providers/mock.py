"""Deterministic scripted providers for zero-cost race and chaos tests."""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections.abc import Awaitable, Callable
from typing import Any

from castle_orchestrator.models import (
    AmendmentKind,
    ChatMessage,
    RouterAction,
    RouterActionType,
    RouterDecision,
    TaskHandle,
)
from castle_orchestrator.providers.base import LLMTurnResponse, ToolCall, ToolSpec

RouteHandler = Callable[
    [ChatMessage, list[ChatMessage], list[TaskHandle]],
    RouterDecision | Awaitable[RouterDecision],
]
WorkerStepHandler = Callable[
    [str, list[dict[str, Any]], list[ToolSpec]],
    LLMTurnResponse | Awaitable[LLMTurnResponse],
]
PeerQueryHandler = Callable[
    [str, list[dict[str, Any]], str],
    str | Awaitable[str],
]


class ScriptedLLMClient:
    """Programmable LLM mock supporting exact delays and async synchronization barriers."""

    def __init__(
        self,
        route_handler: RouteHandler,
        worker_handler: WorkerStepHandler,
        peer_handler: PeerQueryHandler | None = None,
    ) -> None:
        self._route_handler = route_handler
        self._worker_handler = worker_handler
        self._peer_handler = peer_handler
        self.route_calls: list[tuple[ChatMessage, list[TaskHandle]]] = []
        self.worker_calls: list[dict[str, Any]] = []
        self.peer_calls: list[str] = []

    async def route_message(
        self,
        message: ChatMessage,
        recent_messages: list[ChatMessage],
        active_handles: list[TaskHandle],
    ) -> RouterDecision:
        self.route_calls.append(
            (
                message.model_copy(deep=True),
                [h.model_copy(deep=True) for h in active_handles],
            )
        )
        res = self._route_handler(message, recent_messages, active_handles)
        if isinstance(res, Awaitable):
            return await res
        return res

    async def worker_step(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> LLMTurnResponse:
        self.worker_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": copy.deepcopy(messages),
            }
        )
        res = self._worker_handler(system_prompt, messages, tools)
        if isinstance(res, Awaitable):
            return await res
        return res

    async def answer_peer_query(
        self,
        system_prompt: str,
        worker_context: list[dict[str, Any]],
        question: str,
    ) -> str:
        self.peer_calls.append(question)
        if self._peer_handler is None:
            return f"Peer summary for '{question}': context_turns={len(worker_context)}"
        res = self._peer_handler(system_prompt, worker_context, question)
        if isinstance(res, Awaitable):
            return await res
        return res


class FakeMarketDataClient:
    """Deterministic market data provider with configurable latency, hooks, and failures."""

    def __init__(
        self,
        delays: dict[str, float] | None = None,
        before_call_hook: Callable[[str, str], Awaitable[None]] | None = None,
        failures: dict[str, Exception | Callable[[], Exception]] | None = None,
        *,
        default_delay: float = 0.0,
    ) -> None:
        self._delays = delays or {}
        self._default_delay = max(0.0, default_delay)
        self._before_call_hook = before_call_hook
        self._failures = failures or {}
        self.call_counts: dict[str, int] = {}
        self._fixtures: dict[str, dict[str, Any]] = {
            "NVDA": {
                "name": "Nvidia Corp",
                "close": 151.72,
                "period_return_pct": -7.4,
                "annualized_realized_vol_pct": 42.1,
                "headline": "NVDA unveils next-gen rack architecture",
            },
            "AMD": {
                "name": "Advanced Micro Devices",
                "close": 138.40,
                "period_return_pct": 3.2,
                "annualized_realized_vol_pct": 46.8,
                "headline": "AMD expands data-center GPU supply",
            },
            "AVGO": {
                "name": "Broadcom Inc",
                "close": 176.25,
                "period_return_pct": 5.9,
                "annualized_realized_vol_pct": 35.4,
                "headline": "Broadcom custom ASIC demand accelerates",
            },
            "AAPL": {
                "name": "Apple Inc",
                "close": 237.80,
                "period_return_pct": 2.1,
                "annualized_realized_vol_pct": 19.3,
                "headline": "Apple services margin hits record high",
            },
            "TSLA": {
                "name": "Tesla Inc",
                "close": 342.10,
                "period_return_pct": 11.4,
                "annualized_realized_vol_pct": 58.2,
                "headline": "Tesla autonomous fleet update scheduled",
            },
            "TSM": {
                "name": "Taiwan Semiconductor",
                "close": 214.60,
                "period_return_pct": 6.4,
                "annualized_realized_vol_pct": 33.8,
                "headline": "TSM 2nm wafer capacity booked through next year",
            },
            "MU": {
                "name": "Micron Technology",
                "close": 112.90,
                "period_return_pct": -3.1,
                "annualized_realized_vol_pct": 48.5,
                "headline": "Micron HBM4 qualification samples ship to hyperscalers",
            },
            "MSFT": {
                "name": "Microsoft Corp",
                "close": 448.15,
                "period_return_pct": 4.2,
                "annualized_realized_vol_pct": 21.4,
                "headline": "Microsoft Azure AI capex guidance beats consensus",
            },
            "META": {
                "name": "Meta Platforms",
                "close": 618.40,
                "period_return_pct": 7.8,
                "annualized_realized_vol_pct": 34.1,
                "headline": "Meta ad-ranking latency drops 18% on custom silicon",
            },
            "GOOG": {
                "name": "Alphabet Inc",
                "close": 196.30,
                "period_return_pct": 3.5,
                "annualized_realized_vol_pct": 24.7,
                "headline": "Alphabet TPU cluster powers search reasoning rollout",
            },
            "AMZN": {
                "name": "Amazon.com Inc",
                "close": 229.85,
                "period_return_pct": 5.1,
                "annualized_realized_vol_pct": 26.2,
                "headline": "AWS Trainium3 instances open in US-East",
            },
            "PLTR": {
                "name": "Palantir Technologies",
                "close": 84.50,
                "period_return_pct": 14.6,
                "annualized_realized_vol_pct": 61.9,
                "headline": "Palantir AIP commercial deal count accelerates",
            },
            "COIN": {
                "name": "Coinbase Global",
                "close": 289.40,
                "period_return_pct": 9.3,
                "annualized_realized_vol_pct": 68.4,
                "headline": "Coinbase institutional custody volumes hit quarterly high",
            },
            "SPY": {
                "name": "SPDR S&P 500 ETF",
                "close": 611.20,
                "period_return_pct": 1.8,
                "annualized_realized_vol_pct": 13.6,
                "headline": "S&P 500 breadth widens across tech and industrials",
            },
            "QQQ": {
                "name": "Invesco QQQ Trust",
                "close": 528.75,
                "period_return_pct": 2.9,
                "annualized_realized_vol_pct": 17.9,
                "headline": "Nasdaq-100 semis weight reaches new high",
            },
        }

    async def _simulate(self, method: str, ticker: str, *, extra: str | None = None) -> str:
        symbol = ticker.strip().upper()
        base_key = f"{method}:{symbol}"
        detailed_key = f"{base_key}:{extra}" if extra is not None else base_key
        self.call_counts[detailed_key] = self.call_counts.get(detailed_key, 0) + 1

        if self._before_call_hook is not None:
            await self._before_call_hook(method, symbol)

        delay = self._delays.get(
            detailed_key,
            self._delays.get(base_key, self._delays.get(symbol, self._default_delay)),
        )
        if delay > 0:
            await asyncio.sleep(delay)

        failure = self._failures.get(
            detailed_key,
            self._failures.get(base_key, self._failures.get(symbol)),
        )
        if failure is not None:
            exc = failure() if callable(failure) else copy.copy(failure)
            raise exc

        return symbol

    async def get_ticker_details(self, ticker: str) -> dict[str, Any]:
        symbol = await self._simulate("get_ticker_details", ticker)
        fx = self._fixtures.get(symbol, {})
        return {
            "ticker": symbol,
            "name": fx.get("name", f"{symbol} Corp"),
            "primary_exchange": "XNAS",
        }

    async def get_live_quote(self, ticker: str) -> dict[str, Any]:
        symbol = await self._simulate("get_live_quote", ticker)
        fx = self._fixtures.get(symbol, {})
        price = fx.get("close", 100.0)
        prev_close = round(price * 0.99, 2)
        return {
            "ticker": symbol,
            "price": price,
            "todays_change": round(price - prev_close, 2),
            "todays_change_pct": 1.01,
            "day_open": prev_close,
            "day_high": round(price * 1.02, 2),
            "day_low": round(price * 0.98, 2),
            "day_volume": 45_000_000,
            "prev_close": prev_close,
        }

    async def get_daily_bars(self, ticker: str, days: int = 30) -> dict[str, Any]:
        symbol = await self._simulate("get_daily_bars", ticker, extra=str(days))
        fx = self._fixtures.get(symbol, {})
        return {
            "ticker": symbol,
            "bars_count": days,
            "last_close": fx.get("close", 100.0),
            "period_return_pct": fx.get("period_return_pct", 1.5),
            "annualized_realized_vol_pct": fx.get("annualized_realized_vol_pct", 25.0),
        }

    async def get_news(self, ticker: str, limit: int = 5) -> dict[str, Any]:
        symbol = await self._simulate("get_news", ticker, extra=str(limit))
        fx = self._fixtures.get(symbol, {})
        return {
            "ticker": symbol,
            "count": 1,
            "articles": [
                {
                    "title": fx.get("headline", f"{symbol} quarterly update"),
                    "published_utc": "2026-12-03T14:00:00Z",
                    "publisher": "MockWire",
                }
            ],
        }


_KNOWN_DEMO_TICKERS = {
    "NVDA", "AMD", "AVGO", "TSM", "MU",
    "AAPL", "MSFT", "META", "GOOG", "AMZN",
    "TSLA", "PLTR", "COIN", "SPY", "QQQ",
}
_DEFAULT_MENTION_RE = re.compile(r"(?<!\w)@castle(?!\w)", re.IGNORECASE)


def strip_bot_mention(text: str, bot_mention: str = "@castle") -> str:
    """Strip @castle wake-word mentions on token boundaries before parsing intent or tickers."""
    mention = bot_mention.strip()
    if not mention:
        return text.strip()
    pattern = (
        _DEFAULT_MENTION_RE
        if mention.lower() == "@castle"
        else re.compile(rf"(?<!\w){re.escape(mention)}(?!\w)", re.IGNORECASE)
    )
    without_mention = pattern.sub(" ", text)
    without_leading_punct = re.sub(r"^\s*[,:;]+\s*", "", without_mention)
    return re.sub(r"[ \t]{2,}", " ", without_leading_punct).strip()


def _extract_demo_tickers(text: str, bot_mention: str = "@castle") -> list[str]:
    cleaned = strip_bot_mention(text, bot_mention=bot_mention)
    excluded_tokens = {"CASTLE"}
    mention_word = bot_mention.strip().lstrip("@").upper()
    if mention_word:
        excluded_tokens.add(mention_word)

    found: list[str] = []
    for tok in re.findall(r"(?<![A-Za-z0-9_@])\$?([A-Za-z]{2,5})\b", cleaned):
        sym = tok.upper()
        if sym in excluded_tokens:
            continue
        if sym in _KNOWN_DEMO_TICKERS and sym not in found:
            found.append(sym)
    return found


def build_demo_mock_llm(
    *,
    step_delay_s: float = 0.0,
    bot_mention: str = "@castle",
) -> ScriptedLLMClient:
    """Rule-based mock LLM for running the API server without live API keys."""

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        cleaned = strip_bot_mention(msg.text, bot_mention=bot_mention)
        low = cleaned.lower()
        tickers = _extract_demo_tickers(cleaned, bot_mention=bot_mention)
        active_own = [h for h in handles if h.owner_id == msg.sender_id and not h.status.is_terminal]
        done_any = [h for h in handles if h.status.value == "COMPLETED"]

        replied_handle: TaskHandle | None = None
        if msg.reply_to_message_id:
            for h in reversed(handles):
                if msg.reply_to_message_id in (
                    h.origin_message_id,
                    h.last_outbound_message_id,
                    *h.related_message_ids,
                ):
                    replied_handle = h
                    break

        if (
            not tickers
            and "cancel" not in low
            and "stop" not in low
            and (
                low
                in {
                    "gm",
                    "gn",
                    "lol",
                    "lmao",
                    "nice",
                    "brb",
                    "nvm",
                    "nevermind",
                    "never mind",
                    "disregard",
                }
                or low.startswith(("gm ", "lol ", "lmao ", "nvm ", "disregard "))
                or any(
                    p in low
                    for p in (
                        "coffee",
                        "futures",
                        "10y yields",
                        "wild tape",
                        "opening print",
                        "candle",
                        "lunch",
                        "who ordered",
                    )
                )
            )
        ):
            return RouterDecision(
                actions=[RouterAction(action=RouterActionType.IGNORE, reason="Demo banter filter")],
                reasoning="Banter ignored",
            )

        if not tickers and (
            low in {"", "hi", "hey", "hello", "yo", "ping"}
            or any(p in low for p in ("are you online", "what can you", "help"))
        ):
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.DIRECT_REPLY,
                        direct_reply_text=(
                            "Castle Demo Mode online! Mention @castle with NVDA, AMD, AAPL, TSLA, AVGO, "
                            "or try amending/cancelling mid-flight."
                        ),
                        reason="Meta query",
                    )
                ],
                reasoning="Meta direct reply",
            )

        if "cancel" in low or "stop" in low:
            cancel_target = (
                replied_handle
                if (replied_handle is not None and not replied_handle.status.is_terminal)
                else (active_own[-1] if active_own else None)
            )
            if cancel_target is None:
                for h in reversed(handles):
                    if not h.status.is_terminal and h.owner_name.lower() in low:
                        cancel_target = h
                        break
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.CANCEL_TASK,
                        target_task_id=cancel_target.task_id if cancel_target else None,
                        reason="Demo cancel",
                    )
                ],
                reasoning="Cancel active task",
            )

        pivot_target = (
            replied_handle
            if (replied_handle is not None and not replied_handle.status.is_terminal)
            else (active_own[-1] if active_own else None)
        )
        if pivot_target is not None and any(
            w in low for w in ("scratch", "forget", "instead", "pivot", "switch")
        ):
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=pivot_target.task_id,
                        amendment_kind=AmendmentKind.PIVOT,
                        tickers=tickers or ["TSLA"],
                        prompt=cleaned or msg.text,
                        reason="Demo pivot",
                    )
                ],
                reasoning="Pivot active task",
            )

        add_target = (
            replied_handle
            if (replied_handle is not None and not replied_handle.status.is_terminal)
            else (active_own[-1] if active_own else None)
        )
        if add_target is not None and any(w in low for w in ("also", "add", "too", "include")):
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=add_target.task_id,
                        amendment_kind=AmendmentKind.ADDITIVE,
                        tickers=tickers,
                        prompt=cleaned or msg.text,
                        reason="Demo additive amend",
                    )
                ],
                reasoning="Additive amendment",
            )

        extend_target = (
            replied_handle
            if (replied_handle is not None and replied_handle.status.value == "COMPLETED")
            else (
                done_any[-1]
                if done_any
                and (low.startswith("yes") or "follow up" in low or "compare that" in low)
                else None
            )
        )
        if extend_target is not None:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.EXTEND_TASK,
                        target_task_id=extend_target.task_id,
                        tickers=tickers,
                        prompt=cleaned or msg.text,
                        reason="Demo extension",
                    )
                ],
                reasoning="Extend warm task",
            )

        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=", ".join(tickers) if tickers else (cleaned[:40] or msg.text[:40]),
                    tickers=tickers or ["NVDA"],
                    prompt=cleaned or msg.text,
                    reason="Demo new task",
                )
            ],
            reasoning="New research task",
        )

    async def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if step_delay_s > 0:
            await asyncio.sleep(step_delay_s)
        joined = json.dumps(messages, default=str)
        needed = _extract_demo_tickers(joined, bot_mention=bot_mention) or ["NVDA"]
        fetched_results: dict[str, dict[str, Any]] = {}
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, dict) and blk.get("type") == "tool_result":
                        try:
                            data = json.loads(str(blk.get("content", "{}")))
                            if "ticker" in data:
                                fetched_results[str(data["ticker"]).upper()] = data
                        except json.JSONDecodeError:
                            pass

        missing = [sym for sym in needed if sym not in fetched_results]
        if missing:
            return LLMTurnResponse(
                tool_calls=[
                    ToolCall(
                        id=f"tc_demo_{sym}_{len(messages)}",
                        name="get_live_quote",
                        arguments={"ticker": sym},
                    )
                    for sym in missing
                ],
                stop_reason="tool_use",
                input_tokens=80,
                output_tokens=25,
            )

        parts = [
            f"{sym}: live quote ${data.get('price', 'N/A')}"
            for sym, data in fetched_results.items()
            if sym in needed
        ]
        return LLMTurnResponse(
            text=" | ".join(parts) if parts else "Mock analysis complete.",
            stop_reason="end_turn",
            input_tokens=110,
            output_tokens=30,
        )

    return ScriptedLLMClient(route_handler, worker_handler)
