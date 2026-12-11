"""Deterministic tests for ToolRegistry, Massive rate/timeout guards, and PeerContextDirectory."""

import asyncio
from typing import Any

from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.orchestrator import ChatOrchestrator
from castle_orchestrator.engine.peer_directory import PeerContextDirectory
from castle_orchestrator.engine.worker import TaskWorker
from castle_orchestrator.events import EventBus
from castle_orchestrator.models import (
    ChatMessage,
    RouterAction,
    RouterActionType,
    RouterDecision,
    TaskHandle,
    TaskStatus,
)
from castle_orchestrator.providers.base import LLMTurnResponse, ToolSpec
from castle_orchestrator.providers.claude import format_peer_context
from castle_orchestrator.providers.mock import FakeMarketDataClient, ScriptedLLMClient
from castle_orchestrator.tools.market_tools import ToolRegistry
from castle_orchestrator.tools.single_flight import SingleFlightCache


async def test_tool_validation_clamping_and_failed_telemetry_on_error_returns() -> None:
    events = EventBus()
    market = FakeMarketDataClient()
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    tools = ToolRegistry(market, cache, events)

    # Missing ticker -> actionable error and tool_call_failed telemetry (not tool_call_completed).
    bad_res = await tools.execute(
        "get_live_quote",
        {},
        chat_id="c1",
        requester_task_id="t1",
        revision=1,
    )
    assert "error" in bad_res
    assert "ticker" in bad_res["error"]

    # Unknown tool -> tool_call_failed telemetry.
    unk_res = await tools.execute(
        "nonexistent_tool",
        {},
        chat_id="c1",
        requester_task_id="t1",
        revision=1,
    )
    assert "Unknown tool" in unk_res["error"]

    # Out-of-range days=9999 clamps to 365 and shares cache key with explicit days=365.
    r1 = await tools.execute(
        "get_daily_bars",
        {"ticker": "nvda", "days": 9999},
        chat_id="c1",
        requester_task_id="t1",
        revision=1,
    )
    r2 = await tools.execute(
        "get_daily_bars",
        {"ticker": "NVDA", "days": 365},
        chat_id="c1",
        requester_task_id="t1",
        revision=1,
    )
    assert r1["bars_count"] == 365
    assert r2["bars_count"] == 365
    assert market.call_counts["get_daily_bars:NVDA:365"] == 1

    evts = events.history("c1")
    failed = [e for e in evts if e.event_type == "tool_call_failed"]
    completed = [e for e in evts if e.event_type == "tool_call_completed"]
    assert len(failed) == 2
    assert len(completed) == 2


async def test_tool_timeout_and_market_concurrency_cap() -> None:
    events = EventBus()
    active_calls = 0
    max_observed = 0

    class ConcurrencyCheckingMarket(FakeMarketDataClient):
        async def get_live_quote(self, ticker: str) -> dict[str, Any]:
            nonlocal active_calls, max_observed
            active_calls += 1
            max_observed = max(max_observed, active_calls)
            try:
                if ticker == "HANG":
                    await asyncio.sleep(1.0)
                else:
                    await asyncio.sleep(0.03)
                return await super().get_live_quote(ticker)
            finally:
                active_calls -= 1

    cache = SingleFlightCache(default_ttl_seconds=60.0)
    tools = ToolRegistry(
        ConcurrencyCheckingMarket(),
        cache,
        events,
        tool_timeout_seconds=0.05,
        max_market_concurrency=2,
    )

    # Launch 4 distinct tickers concurrently -> semaphore caps concurrent market calls to 2.
    await asyncio.gather(
        *[
            tools.execute(
                "get_live_quote",
                {"ticker": sym},
                chat_id="c1",
                requester_task_id=f"t_{sym}",
                revision=1,
            )
            for sym in ("NVDA", "AMD", "AAPL", "AVGO")
        ]
    )
    assert max_observed <= 2

    # Hanging market call times out cleanly and emits tool_call_failed.
    timeout_res = await tools.execute(
        "get_live_quote",
        {"ticker": "HANG"},
        chat_id="c1",
        requester_task_id="t_hang",
        revision=1,
    )
    assert "error" in timeout_res
    assert any(e.event_type == "tool_call_failed" for e in events.history("c1"))


async def test_peer_directory_only_exposes_and_answers_completed_peers_and_coalesces_queries() -> None:
    events = EventBus()
    peers = PeerContextDirectory(events, warm_ttl_seconds=300.0)
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    tools = ToolRegistry(FakeMarketDataClient(), cache, events, peers)
    peer_calls = 0

    def peer_handler(_sys: str, _ctx: list[dict[str, Any]], question: str) -> str:
        nonlocal peer_calls
        peer_calls += 1
        return f"Synthesis for: {question}"

    llm = ScriptedLLMClient(
        lambda *_: None,  # type: ignore[arg-type]
        lambda _s, _m, _t: LLMTurnResponse(text="ok"),
        peer_handler=peer_handler,
    )

    def _dummy_worker(task_id: str, status: TaskStatus) -> TaskWorker:
        w = TaskWorker(
            handle=TaskHandle(
                task_id=task_id,
                chat_id="c1",
                owner_id="u1",
                owner_name="Alice",
                origin_message_id=f"m_{task_id}",
                status=status,
                revision=2 if status == TaskStatus.COMPLETED else 1,
                topic=f"Topic {task_id}",
                tickers=["NVDA"],
            ),
            initial_prompt="Check NVDA",
            llm_client=llm,
            tool_registry=tools,
            egress=None,  # type: ignore[arg-type]
            peer_directory=peers,
            event_bus=events,
            global_semaphore=asyncio.Semaphore(2),
            chat_semaphore=asyncio.Semaphore(2),
        )
        peers.register(w)
        return w

    _dummy_worker("t_running", TaskStatus.RUNNING)
    _dummy_worker("t_cancelled", TaskStatus.CANCELLED)
    _dummy_worker("t_failed", TaskStatus.FAILED)
    _dummy_worker("t_done", TaskStatus.COMPLETED)

    # Only COMPLETED peer appears in find_warm_peers.
    found = peers.find_warm_peers("c1", ["NVDA"])
    assert [h.task_id for h in found] == ["t_done"]

    # Querying a RUNNING or CANCELLED peer fails cleanly with tool_call_failed.
    running_err = await tools.execute(
        "query_peer_worker",
        {"peer_task_id": "t_running", "question": "Any findings?"},
        chat_id="c1",
        requester_task_id="t_ask",
        revision=1,
    )
    assert "only COMPLETED peers" in running_err["error"]

    # Two concurrent identical queries to COMPLETED peer coalesce via SingleFlightCache.
    res_a, res_b = await asyncio.gather(
        tools.execute(
            "query_peer_worker",
            {"peer_task_id": "t_done", "question": "What was NVDA vol?"},
            chat_id="c1",
            requester_task_id="t_ask_1",
            revision=1,
        ),
        tools.execute(
            "query_peer_worker",
            {"peer_task_id": "t_done", "question": "  what   was NVDA vol? "},
            chat_id="c1",
            requester_task_id="t_ask_2",
            revision=1,
        ),
    )
    assert res_a["peer_revision"] == 2
    assert res_b["peer_revision"] == 2
    assert peer_calls == 1

    peer_evts = [e for e in events.history("c1") if e.event_type == "peer_context_queried"]
    assert len(peer_evts) == 1
    assert peer_evts[0].payload["requester_task_id"] is not None


async def test_peer_directory_unregister_and_eviction_prevent_memory_leak() -> None:
    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=msg.text,
                    tickers=["NVDA"],
                    prompt=msg.text,
                    reason="task",
                )
            ]
        )

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text=f"Done: {messages[0]['content']}")

    orch = ChatOrchestrator(
        llm_client=ScriptedLLMClient(route_handler, worker_handler),
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(
            debounce_ms=0,
            max_retained_workers_per_chat=2,
            warm_worker_ttl_seconds=300.0,
        ),
    )

    try:
        for i in range(4):
            await orch.ingest_message(
                ChatMessage(
                    id=f"m_{i}",
                    chat_id="c1",
                    sender_id="u1",
                    sender_name="Alice",
                    text=f"@castle req {i}",
                )
            )
            await orch.wait_idle()

        # Orchestrator eviction must also remove dropped workers from PeerContextDirectory.
        assert len(orch.peers._workers_by_chat["c1"]) == 2
        assert set(orch.peers._workers_by_chat["c1"].keys()) == set(orch._chat_workers["c1"])
    finally:
        await orch.shutdown()


def test_format_peer_context_preserves_early_tool_results_and_truncates_from_front() -> None:
    ctx: list[dict[str, Any]] = [
        {"role": "user", "content": "Compare NVDA and AMD"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "get_live_quote", "input": {"ticker": "NVDA"}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"close": 151.72}'}],
        },
    ]
    # Add 10 intermediate turns so naive [-8:] would have dropped early NVDA tool_result.
    for i in range(10):
        ctx.append({"role": "assistant", "content": f"Step {i} intermediate note"})
        ctx.append({"role": "user", "content": f"Follow up {i}"})

    # Large budget keeps the early tool_result!
    full = format_peer_context(ctx, max_chars=8000)
    assert "151.72" in full
    assert "Follow up 9" in full

    # Tight budget drops oldest entries from the front while keeping the newest entries intact.
    tight = format_peer_context(ctx, max_chars=200)
    assert len(tight) <= 200
    assert "Follow up 9" in tight
    assert "Compare NVDA and AMD" not in tight
