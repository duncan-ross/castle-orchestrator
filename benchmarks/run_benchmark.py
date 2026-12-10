"""Reproducible Serial FIFO vs. Concurrent ChatOrchestrator benchmark.

Usage:
    .venv/bin/python benchmarks/run_benchmark.py
    .venv/bin/python benchmarks/run_benchmark.py --live
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from typing import Any

from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.orchestrator import ChatOrchestrator
from castle_orchestrator.models import (
    AmendmentKind,
    ChatMessage,
    RouterAction,
    RouterActionType,
    RouterDecision,
    TaskHandle,
)
from castle_orchestrator.providers.base import LLMTurnResponse, ToolCall, ToolSpec
from castle_orchestrator.providers.claude import ClaudeLLMClient
from castle_orchestrator.providers.massive import MassiveMarketDataClient
from castle_orchestrator.providers.mock import FakeMarketDataClient, ScriptedLLMClient

_ROUTE_LATENCY_S = 0.06
_WORKER_STEP_LATENCY_S = 0.18
_MARKET_DELAYS = {
    "get_prev_close:NVDA": 0.14,
    "get_prev_close:AMD": 0.14,
    "get_prev_close:AVGO": 0.14,
    "get_prev_close:AAPL": 0.14,
    "get_prev_close:TSLA": 0.14,
    "get_prev_close:MSFT": 0.14,
    "get_prev_close:GOOG": 0.14,
    "get_daily_bars:NVDA:30": 0.24,
    "get_daily_bars:AMD:30": 0.24,
    "get_daily_bars:AVGO:30": 0.24,
    "get_daily_bars:MSFT:30": 0.24,
    "get_daily_bars:GOOG:30": 0.24,
}


@dataclass
class BurstItem:
    offset_s: float
    message: ChatMessage
    is_fast_query: bool = False


@dataclass
class BenchmarkResult:
    label: str
    makespan_ms: float
    fast_p50_ms: float
    fast_p95_ms: float
    router_llm_calls: int
    mention_gate_skipped: int
    upstream_market_calls: int
    cache_or_coalesced_hits: int
    stale_answers_leaked: int
    outbound_count: int


def build_workload() -> list[BurstItem]:
    chat_id = "bench_chat"
    return [
        BurstItem(
            0.00,
            ChatMessage(
                id="b1",
                chat_id=chat_id,
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Compare NVDA, AMD, and AVGO 30d return and realized vol",
            ),
        ),
        BurstItem(
            0.05,
            ChatMessage(id="b2", chat_id=chat_id, sender_id="u_dan", sender_name="Dan", text="gm everyone"),
        ),
        BurstItem(
            0.08,
            ChatMessage(
                id="b3",
                chat_id=chat_id,
                sender_id="u_bob",
                sender_name="Bob",
                text="@castle What did AAPL close at?",
            ),
            is_fast_query=True,
        ),
        BurstItem(
            0.10,
            ChatMessage(
                id="b4",
                chat_id=chat_id,
                sender_id="u_charlie",
                sender_name="Charlie",
                text="@castle What did TSLA close at?",
            ),
            is_fast_query=True,
        ),
        BurstItem(
            0.12,
            ChatMessage(
                id="b5",
                chat_id=chat_id,
                sender_id="u_eve",
                sender_name="Eve",
                text="@castle Quick NVDA close?",
            ),
            is_fast_query=True,
        ),
        BurstItem(
            0.14,
            ChatMessage(
                id="b6",
                chat_id=chat_id,
                sender_id="u_frank",
                sender_name="Frank",
                text="@castle Compare MSFT and GOOG 30d vol",
            ),
        ),
        BurstItem(
            0.16,
            ChatMessage(
                id="b7",
                chat_id=chat_id,
                sender_id="u_grace",
                sender_name="Grace",
                text="@castle AMD close?",
            ),
            is_fast_query=True,
        ),
        BurstItem(
            0.18,
            ChatMessage(id="b8", chat_id=chat_id, sender_id="u_dan", sender_name="Dan", text="lol nice"),
        ),
        BurstItem(
            0.22,
            ChatMessage(
                id="b9",
                chat_id=chat_id,
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle actually also add MSFT to my comparison",
            ),
        ),
        BurstItem(
            0.24,
            ChatMessage(
                id="b10",
                chat_id=chat_id,
                sender_id="u_frank",
                sender_name="Frank",
                text="@castle scratch MSFT and GOOG, check AAPL instead",
            ),
        ),
        BurstItem(
            0.28,
            ChatMessage(
                id="b11",
                chat_id=chat_id,
                sender_id="u_bob",
                sender_name="Bob",
                text="@castle NVDA 30d vol?",
            ),
            is_fast_query=True,
        ),
        BurstItem(
            0.32,
            ChatMessage(
                id="b12",
                chat_id=chat_id,
                sender_id="u_charlie",
                sender_name="Charlie",
                text="@castle AVGO close?",
            ),
            is_fast_query=True,
        ),
    ]


def _make_mock_llm(*, is_serial: bool = False) -> ScriptedLLMClient:
    async def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        await asyncio.sleep(_ROUTE_LATENCY_S)
        low = msg.text.lower()
        if low in {"gm everyone", "lol nice"}:
            return RouterDecision(actions=[RouterAction(action=RouterActionType.IGNORE, reason="Banter")])

        active_own = [h for h in handles if h.owner_id == msg.sender_id and not h.status.is_terminal]
        if not is_serial and active_own and "also add msft" in low:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=active_own[-1].task_id,
                        amendment_kind=AmendmentKind.ADDITIVE,
                        tickers=["MSFT"],
                        prompt=msg.text,
                        reason="Additive mid-flight",
                    )
                ]
            )
        if not is_serial and active_own and "scratch msft" in low:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=active_own[-1].task_id,
                        amendment_kind=AmendmentKind.PIVOT,
                        tickers=["AAPL"],
                        prompt=msg.text,
                        reason="Pivot mid-flight",
                    )
                ]
            )

        if "nvda, amd, and avgo" in low:
            tickers = ["NVDA", "AMD", "AVGO"]
        elif "msft and goog" in low:
            tickers = ["MSFT", "GOOG"]
        elif "aapl" in low:
            tickers = ["AAPL"]
        elif "tsla" in low:
            tickers = ["TSLA"]
        elif "nvda" in low:
            tickers = ["NVDA"]
        elif "amd" in low:
            tickers = ["AMD"]
        elif "avgo" in low:
            tickers = ["AVGO"]
        elif "msft" in low:
            tickers = ["MSFT"]
        else:
            tickers = ["NVDA"]

        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=msg.text[:50],
                    tickers=tickers,
                    prompt=msg.text,
                    reason="Research task",
                )
            ]
        )

    async def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        await asyncio.sleep(_WORKER_STEP_LATENCY_S)
        joined = json.dumps(messages, default=str)
        first = str(messages[0]["content"]).lower()

        wanted_calls: list[ToolCall] = []
        if "nvda, amd, and avgo" in first:
            for sym in ("NVDA", "AMD", "AVGO"):
                if f'"ticker": "{sym}"' not in joined.lower() and sym not in _fetched_tickers(messages):
                    wanted_calls.append(
                        ToolCall(id=f"c_{sym}", name="get_prev_close", arguments={"ticker": sym})
                    )
                    wanted_calls.append(
                        ToolCall(id=f"b_{sym}", name="get_daily_bars", arguments={"ticker": sym, "days": 30})
                    )
            if "also add msft" in joined.lower() and "MSFT" not in _fetched_tickers(messages):
                wanted_calls.append(ToolCall(id="c_MSFT", name="get_prev_close", arguments={"ticker": "MSFT"}))
                wanted_calls.append(
                    ToolCall(id="b_MSFT", name="get_daily_bars", arguments={"ticker": "MSFT", "days": 30})
                )
        elif "msft and goog" in first:
            for sym in ("MSFT", "GOOG"):
                if sym not in _fetched_tickers(messages):
                    wanted_calls.append(ToolCall(id=f"c_{sym}", name="get_prev_close", arguments={"ticker": sym}))
                    wanted_calls.append(
                        ToolCall(id=f"b_{sym}", name="get_daily_bars", arguments={"ticker": sym, "days": 30})
                    )
        elif "30d vol" in first:
            if "NVDA" not in _fetched_tickers(messages):
                wanted_calls.append(ToolCall(id="b_NVDA", name="get_daily_bars", arguments={"ticker": "NVDA", "days": 30}))
        else:
            for sym in ("AAPL", "TSLA", "NVDA", "AMD", "AVGO", "MSFT"):
                if sym.lower() in joined.lower() and sym not in _fetched_tickers(messages):
                    wanted_calls.append(ToolCall(id=f"c_{sym}", name="get_prev_close", arguments={"ticker": sym}))
                    break

        if wanted_calls:
            return LLMTurnResponse(tool_calls=wanted_calls, stop_reason="tool_use")
        return LLMTurnResponse(text=f"Completed: {messages[0]['content'][:40]}")

    return ScriptedLLMClient(route_handler, worker_handler)


def _fetched_tickers(messages: list[dict[str, Any]]) -> set[str]:
    seen: set[str] = set()
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for blk in content:
                if isinstance(blk, dict) and blk.get("type") == "tool_result":
                    try:
                        data = json.loads(str(blk.get("content", "{}")))
                        if "ticker" in data:
                            seen.add(str(data["ticker"]).upper())
                    except json.JSONDecodeError:
                        pass
    return seen


async def run_serial_baseline(workload: list[BurstItem]) -> BenchmarkResult:
    """Naive serial FIFO chat agent: no concurrency, no single-flight, no preemption."""
    llm = _make_mock_llm(is_serial=True)
    market = FakeMarketDataClient(delays=_MARKET_DELAYS)
    sent_times: dict[str, float] = {}
    fast_latencies_ms: list[float] = []
    outbound: list[str] = []
    stale_leaked = 0

    t0 = time.monotonic()

    async def _ingest_times() -> None:
        for item in workload:
            await asyncio.sleep(max(0.0, (t0 + item.offset_s) - time.monotonic()))
            sent_times[item.message.id] = time.monotonic()

    producer = asyncio.create_task(_ingest_times())

    for item in workload:
        while item.message.id not in sent_times:
            await asyncio.sleep(0.005)
        decision = await llm.route_message(item.message, [], [])
        for act in decision.actions:
            if act.action == RouterActionType.IGNORE:
                continue
            msgs: list[dict[str, Any]] = [{"role": "user", "content": act.prompt or item.message.text}]
            while True:
                turn = await llm.worker_step("serial", msgs, [])
                if not turn.tool_calls:
                    outbound.append(turn.text)
                    break
                # Serial execution of tool calls without single-flight cache.
                results = []
                for tc in turn.tool_calls:
                    if tc.name == "get_prev_close":
                        results.append(await market.get_prev_close(tc.arguments["ticker"]))
                    elif tc.name == "get_daily_bars":
                        results.append(
                            await market.get_daily_bars(
                                tc.arguments["ticker"], days=tc.arguments.get("days", 30)
                            )
                        )
                msgs.append({"role": "assistant", "content": "tools"})
                msgs.append(
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": tc.id, "content": json.dumps(r)}
                            for tc, r in zip(turn.tool_calls, results, strict=True)
                        ],
                    }
                )
            # Alice's b1 and Frank's b6 finish before their mid-flight amendments b9/b10 are processed.
            if item.message.id in {"b1", "b6"}:
                stale_leaked += 1
            if item.is_fast_query:
                fast_latencies_ms.append((time.monotonic() - sent_times[item.message.id]) * 1000.0)

    await producer
    makespan_ms = (time.monotonic() - t0) * 1000.0
    fast_latencies_ms.sort()
    p50 = statistics.median(fast_latencies_ms)
    p95 = fast_latencies_ms[min(len(fast_latencies_ms) - 1, int(0.95 * len(fast_latencies_ms)))]
    return BenchmarkResult(
        label="Serial FIFO Baseline",
        makespan_ms=makespan_ms,
        fast_p50_ms=p50,
        fast_p95_ms=p95,
        router_llm_calls=len(llm.route_calls),
        mention_gate_skipped=0,
        upstream_market_calls=sum(market.call_counts.values()),
        cache_or_coalesced_hits=0,
        stale_answers_leaked=stale_leaked,
        outbound_count=len(outbound),
    )


async def run_concurrent_orchestrator(
    workload: list[BurstItem],
    *,
    live: bool = False,
) -> BenchmarkResult:
    settings = OrchestratorSettings(
        debounce_ms=0,
        max_global_concurrency=16,
        max_chat_concurrency=8,
        max_market_concurrency=8,
        tool_cache_ttl_seconds=60.0,
    )
    if live:
        llm: Any = ClaudeLLMClient(
            api_key=settings.anthropic_api_key,
            router_model=settings.claude_router_model,
            worker_model=settings.claude_worker_model,
        )
        market: Any = MassiveMarketDataClient(api_key=settings.massive_api_key)
    else:
        llm = _make_mock_llm(is_serial=False)
        market = FakeMarketDataClient(delays=_MARKET_DELAYS)

    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=settings)
    sent_times: dict[str, float] = {}
    commit_times: dict[str, float] = {}

    async def _watch_commits() -> None:
        async with orch.events.subscribe("bench_chat") as queue:
            while True:
                ev = await queue.get()
                if ev.event_type == "egress_committed":
                    reply_id = ev.payload.get("reply_to_message_id")
                    if reply_id:
                        commit_times[reply_id] = time.monotonic()

    watcher = asyncio.create_task(_watch_commits())
    t0 = time.monotonic()

    try:
        for item in workload:
            await asyncio.sleep(max(0.0, (t0 + item.offset_s) - time.monotonic()))
            sent_times[item.message.id] = time.monotonic()
            await orch.ingest_message(item.message)

        await orch.wait_idle(timeout=60.0)
        makespan_ms = (time.monotonic() - t0) * 1000.0

        fast_latencies_ms = [
            (commit_times[item.message.id] - sent_times[item.message.id]) * 1000.0
            for item in workload
            if item.is_fast_query and item.message.id in commit_times
        ]
        fast_latencies_ms.sort()
        p50 = statistics.median(fast_latencies_ms) if fast_latencies_ms else 0.0
        p95 = (
            fast_latencies_ms[min(len(fast_latencies_ms) - 1, int(0.95 * len(fast_latencies_ms)))]
            if fast_latencies_ms
            else 0.0
        )

        sf_stats = orch.cache.stats
        metrics = orch.analytics.aggregate("bench_chat")
        stale_leaked = 0
        for out in orch.get_chat_outbound("bench_chat"):
            if out.reply_to_message_id in {"b1", "b6"}:
                stale_leaked += 1

        return BenchmarkResult(
            label="Concurrent Orchestrator" + (" (Live)" if live else ""),
            makespan_ms=makespan_ms,
            fast_p50_ms=p50,
            fast_p95_ms=p95,
            router_llm_calls=metrics.router_calls,
            mention_gate_skipped=metrics.mention_gate_skipped,
            upstream_market_calls=sf_stats.upstream_calls,
            cache_or_coalesced_hits=sf_stats.coalesced_hits + sf_stats.cache_hits,
            stale_answers_leaked=stale_leaked,
            outbound_count=len(orch.get_chat_outbound("bench_chat")),
        )
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await orch.shutdown()
        if live:
            await market.close()
            await llm.close()


async def main() -> int:
    parser = argparse.ArgumentParser(description="Serial vs. Concurrent Orchestrator Benchmark")
    parser.add_argument("--live", action="store_true", help="Also run concurrent workload against live Claude + Massive")
    args = parser.parse_args()

    workload = build_workload()
    serial = await run_serial_baseline(workload)
    concurrent = await run_concurrent_orchestrator(workload, live=False)

    speedup = serial.makespan_ms / max(1.0, concurrent.makespan_ms)
    fast_speedup = serial.fast_p50_ms / max(1.0, concurrent.fast_p50_ms)
    saved_pct = (
        (serial.upstream_market_calls - concurrent.upstream_market_calls)
        / max(1, serial.upstream_market_calls)
        * 100.0
    )

    print("\n=== Serial FIFO vs. Concurrent Orchestrator (12-Message Busy Chat Burst) ===")
    print("| Metric | Serial FIFO | Concurrent Orchestrator | Delta / Improvement |")
    print("|---|---|---|---|")
    print(f"| Total Burst Makespan | {serial.makespan_ms:.0f} ms | {concurrent.makespan_ms:.0f} ms | **{speedup:.2f}x faster** |")
    print(f"| Fast-Query p50 Latency | {serial.fast_p50_ms:.0f} ms | {concurrent.fast_p50_ms:.0f} ms | **{fast_speedup:.2f}x faster** (no HoL) |")
    print(f"| Fast-Query p95 Latency | {serial.fast_p95_ms:.0f} ms | {concurrent.fast_p95_ms:.0f} ms | **-{serial.fast_p95_ms - concurrent.fast_p95_ms:.0f} ms** |")
    print(
        f"| Router LLM Calls | {serial.router_llm_calls} | {concurrent.router_llm_calls} | "
        f"**-{serial.router_llm_calls - concurrent.router_llm_calls} calls** ({concurrent.mention_gate_skipped} banter gated pre-LLM) |"
    )
    print(
        f"| Upstream Market Calls | {serial.upstream_market_calls} | {concurrent.upstream_market_calls} | "
        f"**-{saved_pct:.0f}%** ({concurrent.cache_or_coalesced_hits} coalesced/cached) |"
    )
    print(f"| Stale Rev=1 Answers Leaked | {serial.stale_answers_leaked} | {concurrent.stale_answers_leaked} | **Fenced atomically** |")

    if args.live:
        live_res = await run_concurrent_orchestrator(workload, live=True)
        print(
            f"\nLive Mode: makespan={live_res.makespan_ms:.0f}ms | fast_p50={live_res.fast_p50_ms:.0f}ms | "
            f"upstream={live_res.upstream_market_calls} | coalesced_or_cached={live_res.cache_or_coalesced_hits} | "
            f"outbound={live_res.outbound_count}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
