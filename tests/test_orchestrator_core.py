"""End-to-end deterministic concurrency, amendment, pivot, peer, and debounce tests."""

import asyncio
import json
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
    TaskStatus,
)
from castle_orchestrator.providers.base import LLMTurnResponse, ToolCall, ToolSpec
from castle_orchestrator.providers.mock import FakeMarketDataClient, ScriptedLLMClient


def _settings(debounce_ms: int = 0) -> OrchestratorSettings:
    return OrchestratorSettings(
        debounce_ms=debounce_ms,
        max_global_concurrency=8,
        max_chat_concurrency=4,
        tool_cache_ttl_seconds=60.0,
    )


async def test_non_hol_concurrent_execution_across_users_and_banter_ignored() -> None:
    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        if "gm" in msg.text.lower():
            return RouterDecision(
                actions=[RouterAction(action=RouterActionType.IGNORE, reason="Human banter")]
            )
        if "NVDA" in msg.text:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.NEW_TASK,
                        topic="NVDA research",
                        tickers=["NVDA"],
                        prompt=msg.text,
                        reason="New research request",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="AAPL quote",
                    tickers=["AAPL"],
                    prompt=msg.text,
                    reason="Fast quote lookup",
                )
            ]
        )

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if len(messages) == 1:
            text = str(messages[0]["content"])
            ticker = "NVDA" if "NVDA" in text else "AAPL"
            return LLMTurnResponse(
                tool_calls=[
                    ToolCall(id=f"tc_{ticker}", name="get_prev_close", arguments={"ticker": ticker})
                ],
                stop_reason="tool_use",
            )
        tool_payload = json.loads(messages[-1]["content"][0]["content"])
        return LLMTurnResponse(
            text=f"{tool_payload['ticker']} closed at ${tool_payload['close']}"
        )

    nvda_entered = asyncio.Event()
    release_nvda = asyncio.Event()

    async def before_call(_method: str, ticker: str) -> None:
        if ticker == "NVDA":
            nvda_entered.set()
            await release_nvda.wait()

    market = FakeMarketDataClient(before_call_hook=before_call)
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        alice_msg = ChatMessage(
            id="m_alice",
            chat_id="c1",
            sender_id="u_alice",
            sender_name="Alice",
            text="@castle Check NVDA",
        )
        banter_msg = ChatMessage(
            id="m_banter",
            chat_id="c1",
            sender_id="u_dan",
            sender_name="Dan",
            text="gm team",
        )
        bob_msg = ChatMessage(
            id="m_bob",
            chat_id="c1",
            sender_id="u_bob",
            sender_name="Bob",
            text="@castle AAPL close?",
        )

        await orch.ingest_message(alice_msg)
        await asyncio.wait_for(nvda_entered.wait(), timeout=1.0)
        await orch.ingest_message(banter_msg)
        await orch.ingest_message(bob_msg)

        async def _wait_for_bob() -> None:
            while not orch.get_chat_outbound("c1"):
                await asyncio.sleep(0)

        await asyncio.wait_for(_wait_for_bob(), timeout=1.0)
        release_nvda.set()
        await orch.wait_idle()

        outbound = orch.get_chat_outbound("c1")
        assert len(outbound) == 2
        # Un-mentioned banter skipped the LLM router completely (only Alice + Bob routed).
        assert len(llm.route_calls) == 2
        # Bob's fast AAPL lookup finishes first (chat_seq=1) without HoL blocking on Alice's NVDA.
        assert outbound[0].target_sender_name == "Bob"
        assert outbound[0].reply_to_message_id == "m_bob"
        assert "AAPL closed at $237.8" in outbound[0].text

        assert outbound[1].target_sender_name == "Alice"
        assert outbound[1].reply_to_message_id == "m_alice"
        assert "NVDA closed at $151.72" in outbound[1].text
    finally:
        release_nvda.set()
        await orch.shutdown()


async def test_additive_mid_flight_amendment_preserves_prior_tools_and_fences_stale() -> None:
    nvda_done = asyncio.Event()
    allow_draft_finish = asyncio.Event()

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        if "AMD" in msg.text and handles:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=handles[0].task_id,
                        amendment_kind=AmendmentKind.ADDITIVE,
                        prompt=msg.text,
                        tickers=["AMD"],
                        reason="Additive amendment",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="NVDA check",
                    tickers=["NVDA"],
                    prompt=msg.text,
                    reason="Initial task",
                )
            ]
        )

    async def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        joined = json.dumps(messages)
        if "get_prev_close" not in joined and len(messages) == 1:
            return LLMTurnResponse(
                tool_calls=[ToolCall(id="tc_nvda", name="get_prev_close", arguments={"ticker": "NVDA"})],
                stop_reason="tool_use",
            )
        # First tool call returned NVDA; now wait briefly so test can inject additive amendment
        # right while rev=1 is synthesizing (testing both delta preservation and fencing!).
        if "AMD" not in joined:
            nvda_done.set()
            await allow_draft_finish.wait()
            return LLMTurnResponse(text="STALE REV 1 NVDA ONLY")

        # Once AMD amendment is in context, check if AMD has already been fetched.
        if "138.4" not in joined:
            return LLMTurnResponse(
                tool_calls=[ToolCall(id="tc_amd", name="get_prev_close", arguments={"ticker": "AMD"})],
                stop_reason="tool_use",
            )

        return LLMTurnResponse(text="Combined comparison: NVDA $151.72 vs AMD $138.4")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await nvda_done.wait()

        # Inject additive amendment while rev=1 worker is drafting.
        await orch.ingest_message(
            ChatMessage(
                id="m2",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle actually also compare AMD",
            )
        )
        allow_draft_finish.set()
        await orch.wait_idle()

        outbound = orch.get_chat_outbound("c1")
        # Stale rev=1 draft must NEVER be emitted; only one unified rev=2 answer commits!
        assert len(outbound) == 1
        assert outbound[0].revision == 2
        assert "NVDA $151.72 vs AMD $138.4" in outbound[0].text
        # Delta-preserving: NVDA was fetched ONCE (never re-fetched after amendment).
        assert market.call_counts["get_prev_close:NVDA"] == 1
        assert market.call_counts["get_prev_close:AMD"] == 1
    finally:
        await orch.shutdown()


async def test_pivot_mid_flight_aborts_superseded_tools_and_switches_cleanly() -> None:
    nvda_started = asyncio.Event()
    never_finishes_nvda = asyncio.Event()

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        if "TSLA" in msg.text and handles:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=handles[0].task_id,
                        amendment_kind=AmendmentKind.PIVOT,
                        prompt=msg.text,
                        tickers=["TSLA"],
                        reason="Pivot to TSLA",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="NVDA check",
                    tickers=["NVDA"],
                    prompt=msg.text,
                    reason="Initial",
                )
            ]
        )

    async def before_call(_method: str, ticker: str) -> None:
        if ticker == "NVDA":
            nvda_started.set()
            await never_finishes_nvda.wait()

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        joined = json.dumps(messages)
        if "TSLA" in joined:
            if "342.1" not in joined:
                return LLMTurnResponse(
                    tool_calls=[ToolCall(id="tc_tsla", name="get_prev_close", arguments={"ticker": "TSLA"})],
                    stop_reason="tool_use",
                )
            return LLMTurnResponse(text="TSLA close is $342.1")
        return LLMTurnResponse(
            tool_calls=[ToolCall(id="tc_nvda", name="get_prev_close", arguments={"ticker": "NVDA"})],
            stop_reason="tool_use",
        )

    market = FakeMarketDataClient(before_call_hook=before_call)
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await nvda_started.wait()

        # Pivot mid-flight while NVDA tool call is still blocked.
        await orch.ingest_message(
            ChatMessage(
                id="m2",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle scratch NVDA, look at TSLA instead",
            )
        )
        await asyncio.wait_for(orch.wait_idle(), timeout=2.0)

        outbound = orch.get_chat_outbound("c1")
        assert len(outbound) == 1
        assert outbound[0].revision == 2
        assert "TSLA close is $342.1" in outbound[0].text
    finally:
        never_finishes_nvda.set()
        await orch.shutdown()


async def test_cancel_mid_flight_produces_zero_outbound_messages() -> None:
    started = asyncio.Event()
    gate = asyncio.Event()

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        if "cancel" in msg.text.lower() and handles:
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.CANCEL_TASK,
                        target_task_id=handles[0].task_id,
                        reason="User cancelled",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="NVDA research",
                    tickers=["NVDA"],
                    prompt=msg.text,
                    reason="New task",
                )
            ]
        )

    async def before_call(_method: str, _ticker: str) -> None:
        started.set()
        await gate.wait()

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(
            tool_calls=[ToolCall(id="tc1", name="get_prev_close", arguments={"ticker": "NVDA"})],
            stop_reason="tool_use",
        )

    market = FakeMarketDataClient(before_call_hook=before_call)
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await started.wait()
        await orch.ingest_message(
            ChatMessage(
                id="m2",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle cancel that",
            )
        )
        await orch.wait_idle(timeout=2.0)

        assert orch.get_chat_outbound("c1") == []
        assert orch.get_task_handles("c1")[0].status == TaskStatus.CANCELLED
    finally:
        gate.set()
        await orch.shutdown()


async def test_peer_context_query_shares_warm_worker_findings() -> None:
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
                    reason="NVDA query",
                )
            ]
        )

    def worker_handler(
        system_prompt: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        joined = json.dumps(messages)
        first = str(messages[0]["content"])
        if "Charlie" in system_prompt:
            if "peer_task_id" not in joined:
                # Extract peer task_id from warm peer hint injected into system prompt.
                marker = "- task_"
                idx = system_prompt.index(marker) + 2
                peer_id = system_prompt[idx:].split(" ")[0]
                return LLMTurnResponse(
                    tool_calls=[
                        ToolCall(
                            id="tc_peer",
                            name="query_peer_worker",
                            arguments={
                                "peer_task_id": peer_id,
                                "question": "What NVDA close did you observe?",
                            },
                        )
                    ],
                    stop_reason="tool_use",
                )
            return LLMTurnResponse(text="Confirmed via warm peer: NVDA close is $151.72")

        # Alice's worker fetches NVDA once.
        if "151.72" not in joined:
            return LLMTurnResponse(
                tool_calls=[ToolCall(id="tc_nvda", name="get_prev_close", arguments={"ticker": "NVDA"})],
                stop_reason="tool_use",
            )
        return LLMTurnResponse(text=f"Alice report ({first}): NVDA $151.72")

    def peer_handler(_sys: str, _ctx: list[dict[str, Any]], _q: str) -> str:
        return "From my isolated context, NVDA prev close was $151.72."

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler, peer_handler=peer_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA close",
            )
        )
        await orch.wait_idle()

        await orch.ingest_message(
            ChatMessage(
                id="m2",
                chat_id="c1",
                sender_id="u_charlie",
                sender_name="Charlie",
                text="@castle What did NVDA close at?",
            )
        )
        await orch.wait_idle()

        outbound = orch.get_chat_outbound("c1")
        assert len(outbound) == 2
        assert "Confirmed via warm peer" in outbound[1].text
        assert market.call_counts["get_prev_close:NVDA"] == 1
        assert len(llm.peer_calls) == 1
    finally:
        await orch.shutdown()


async def test_adaptive_debounce_coalesces_rapid_sender_burst() -> None:
    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.DIRECT_REPLY,
                    direct_reply_text=f"Coalesced: {msg.text}",
                    reason="Direct echo",
                )
            ]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings(debounce_ms=40))

    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="hey @castle")
        )
        await orch.ingest_message(
            ChatMessage(id="m2", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="check NVDA")
        )
        await orch.ingest_message(
            ChatMessage(id="m3", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="and AMD too")
        )
        await orch.wait_idle()

        assert len(llm.route_calls) == 1
        outbound = orch.get_chat_outbound("c1")
        assert len(outbound) == 1
        assert "hey @castle\ncheck NVDA\nand AMD too" in outbound[0].text
    finally:
        await orch.shutdown()


async def test_noisy_neighbor_chat_cannot_starve_global_pool() -> None:
    noisy_entered = asyncio.Event()
    noisy_release = asyncio.Event()
    quiet_done = asyncio.Event()

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        ticker = msg.text.strip().split()[-1].upper()
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=f"{ticker} check",
                    tickers=[ticker],
                    prompt=ticker,
                    reason="Ticker lookup",
                )
            ]
        )

    async def before_call(_method: str, ticker: str) -> None:
        if ticker != "AAPL":
            noisy_entered.set()
            await noisy_release.wait()

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if len(messages) == 1:
            ticker = str(messages[0]["content"]).strip().upper()
            return LLMTurnResponse(
                tool_calls=[
                    ToolCall(id=f"tc_{ticker}", name="get_prev_close", arguments={"ticker": ticker})
                ],
                stop_reason="tool_use",
            )
        payload = json.loads(messages[-1]["content"][0]["content"])
        if payload["ticker"] == "AAPL":
            quiet_done.set()
        return LLMTurnResponse(text=f"{payload['ticker']} ${payload['close']}")

    settings = OrchestratorSettings(
        debounce_ms=0,
        max_global_concurrency=2,
        max_chat_concurrency=1,
        tool_cache_ttl_seconds=60.0,
    )
    market = FakeMarketDataClient(before_call_hook=before_call)
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=settings)

    try:
        for i, sym in enumerate(["NVDA", "AMD", "TSLA", "AVGO"]):
            await orch.ingest_message(
                ChatMessage(
                    id=f"m_noisy_{i}",
                    chat_id="chat_noisy",
                    sender_id=f"u_{i}",
                    sender_name=f"User{i}",
                    text=f"@castle {sym}",
                )
            )
        await asyncio.wait_for(noisy_entered.wait(), timeout=1.0)
        # Allow queued noisy workers to reach semaphore acquisition before quiet chat arrives.
        await asyncio.sleep(0.02)

        await orch.ingest_message(
            ChatMessage(
                id="m_quiet",
                chat_id="chat_quiet",
                sender_id="u_quiet",
                sender_name="QuietUser",
                text="@castle AAPL",
            )
        )

        # Under global->chat ordering this would deadlock/timeout because noisy task #2
        # would hold the 2nd global slot while blocked on chat_noisy's chat_sem.
        await asyncio.wait_for(quiet_done.wait(), timeout=1.0)
        await asyncio.sleep(0.02)

        quiet_out = orch.get_chat_outbound("chat_quiet")
        assert len(quiet_out) == 1
        assert "AAPL $237.8" in quiet_out[0].text
        assert orch.get_chat_outbound("chat_noisy") == []

        noisy_release.set()
        await orch.wait_idle(timeout=2.0)
        assert len(orch.get_chat_outbound("chat_noisy")) == 4
    finally:
        noisy_release.set()
        await orch.shutdown()


async def test_wait_idle_waits_for_in_flight_debounce_flush() -> None:
    route_entered = asyncio.Event()

    async def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        route_entered.set()
        await asyncio.sleep(0.06)
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="Delayed route",
                    tickers=["AAPL"],
                    prompt=msg.text,
                    reason="Test flush tracking",
                )
            ]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="Done after slow route")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings(debounce_ms=15))

    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="@castle AAPL?")
        )
        await asyncio.wait_for(route_entered.wait(), timeout=1.0)
        # Buffer was popped before route_message awaited sleep(0.06); wait_idle must still wait!
        await orch.wait_idle(timeout=2.0)

        outbound = orch.get_chat_outbound("c1")
        assert len(outbound) == 1
        assert outbound[0].text == "Done after slow route"
    finally:
        await orch.shutdown()


async def test_debounce_flush_router_exception_emits_event() -> None:
    def route_handler(
        _msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        raise RuntimeError("Router API 503")

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings(debounce_ms=15))

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await orch.wait_idle(timeout=2.0)

        failed_events = [e for e in orch.events.history("c1") if e.event_type == "router_failed"]
        assert len(failed_events) == 1
        assert failed_events[0].payload["error"] == "Router API 503"
        assert failed_events[0].payload["error_type"] == "RuntimeError"
    finally:
        await orch.shutdown()


async def test_per_chat_route_lock_linearizes_concurrent_flushes() -> None:
    first_routing = asyncio.Event()
    release_first_route = asyncio.Event()
    seen_handles_per_call: list[int] = []

    async def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        seen_handles_per_call.append(len(handles))
        if msg.text == "@castle Check NVDA":
            first_routing.set()
            await release_first_route.wait()
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.NEW_TASK,
                        topic="NVDA",
                        tickers=["NVDA"],
                        prompt=msg.text,
                        reason="First task",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.AMEND_TASK,
                    target_task_id=handles[0].task_id if handles else None,
                    amendment_kind=AmendmentKind.ADDITIVE,
                    prompt=msg.text,
                    tickers=["AMD"],
                    reason="Amend first task",
                )
            ]
        )

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text=f"Processed turns={len(messages)}")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings(debounce_ms=15))

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await asyncio.wait_for(first_routing.wait(), timeout=1.0)

        # Second message arrives after m1's debounce popped and while m1 is still inside route_message.
        await orch.ingest_message(
            ChatMessage(
                id="m2",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle also add AMD",
            )
        )
        await asyncio.sleep(0.03)
        release_first_route.set()

        await orch.wait_idle(timeout=2.0)
        assert seen_handles_per_call == [0, 1]
        assert len(orch.get_task_handles("c1")) == 1
    finally:
        release_first_route.set()
        await orch.shutdown()


async def test_amend_and_extend_ignore_cancelled_and_failed_workers() -> None:
    started = asyncio.Event()
    gate = asyncio.Event()

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        if msg.text == "@castle cancel":
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.CANCEL_TASK,
                        target_task_id=handles[0].task_id,
                        reason="Cancel",
                    )
                ]
            )
        if msg.text == "@castle amend without target":
            # No explicit target_task_id; fallback must NOT pick cancelled task!
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.AMEND_TASK,
                        target_task_id=None,
                        amendment_kind=AmendmentKind.ADDITIVE,
                        prompt="Fresh AMD",
                        tickers=["AMD"],
                        reason="Fallback amend",
                    )
                ]
            )
        if msg.text == "@castle extend cancelled":
            cancelled_id = next(h.task_id for h in handles if h.status == TaskStatus.CANCELLED)
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.EXTEND_TASK,
                        target_task_id=cancelled_id,
                        depends_on=[cancelled_id],
                        prompt="Fresh AAPL",
                        tickers=["AAPL"],
                        reason="Extend dead task",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=msg.text,
                    tickers=["NVDA"],
                    prompt=msg.text,
                    reason="Initial",
                )
            ]
        )

    async def before_call(_method: str, ticker: str) -> None:
        if ticker == "NVDA":
            started.set()
            await gate.wait()

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        prompt = str(messages[0]["content"])
        if "NVDA" in prompt and "prev_close" not in json.dumps(messages):
            return LLMTurnResponse(
                tool_calls=[ToolCall(id="tc_nvda", name="get_prev_close", arguments={"ticker": "NVDA"})],
                stop_reason="tool_use",
            )
        return LLMTurnResponse(text=f"Answer: {prompt}")

    market = FakeMarketDataClient(before_call_hook=before_call)
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m1",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle Check NVDA",
            )
        )
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await orch.ingest_message(
            ChatMessage(id="m2", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="@castle cancel")
        )
        await orch.wait_idle(timeout=2.0)

        await orch.ingest_message(
            ChatMessage(
                id="m3",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle amend without target",
            )
        )
        await orch.ingest_message(
            ChatMessage(
                id="m4",
                chat_id="c1",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle extend cancelled",
            )
        )
        await orch.wait_idle(timeout=2.0)

        handles = orch.get_task_handles("c1")
        assert handles[0].status == TaskStatus.CANCELLED
        assert len(handles) == 3
        assert handles[1].status == TaskStatus.COMPLETED
        assert handles[2].status == TaskStatus.COMPLETED
        assert handles[2].depends_on == []

        outbound_texts = [m.text for m in orch.get_chat_outbound("c1")]
        assert outbound_texts == ["Answer: Fresh AMD", "Answer: Fresh AAPL"]

        event_types = [e.event_type for e in orch.events.history("c1")]
        assert "amend_fallback_new_task" in event_types
        assert "extend_fallback_new_task" in event_types
    finally:
        gate.set()
        await orch.shutdown()


async def test_cancel_noop_emits_telemetry_event() -> None:
    def route_handler(
        _msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.CANCEL_TASK,
                    target_task_id=None,
                    reason="Cancel nonexistent",
                )
            ]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=_settings())

    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c1", sender_id="u_alice", sender_name="Alice", text="@castle cancel")
        )
        await orch.wait_idle()

        noops = [e for e in orch.events.history("c1") if e.event_type == "cancel_noop"]
        assert len(noops) == 1
        assert noops[0].payload["reason"] == "not_found"
    finally:
        await orch.shutdown()


async def test_worker_retention_eviction_bounds_memory() -> None:
    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic=msg.text,
                    tickers=["AAPL"],
                    prompt=msg.text,
                    reason="Simple task",
                )
            ]
        )

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text=f"Done: {messages[0]['content']}")

    settings = OrchestratorSettings(
        debounce_ms=0,
        max_retained_workers_per_chat=3,
        warm_worker_ttl_seconds=300.0,
    )
    market = FakeMarketDataClient()
    llm = ScriptedLLMClient(route_handler, worker_handler)
    orch = ChatOrchestrator(llm_client=llm, market_client=market, settings=settings)

    try:
        for i in range(6):
            await orch.ingest_message(
                ChatMessage(
                    id=f"m_{i}",
                    chat_id="c1",
                    sender_id="u_alice",
                    sender_name="Alice",
                    text=f"@castle q{i}",
                )
            )
            await orch.wait_idle()

        assert len(orch._chat_workers["c1"]) == 3
        assert len(orch._workers) == 3
        assert len(orch.egress._fences) == 3
    finally:
        await orch.shutdown()


async def test_mention_gate_skips_non_castle_messages_with_zero_route_calls_while_recording_history() -> None:
    seen_recent_ids: list[list[str]] = []

    def route_handler(
        msg: ChatMessage, recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        seen_recent_ids.append([m.id for m in recent])
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.DIRECT_REPLY,
                    direct_reply_text=f"Routed: {msg.text}",
                    reason="Direct reply",
                )
            ]
        )

    llm = ScriptedLLMClient(route_handler, lambda *_: LLMTurnResponse(text="unused"))
    orch = ChatOrchestrator(
        llm_client=llm,
        market_client=FakeMarketDataClient(),
        settings=_settings(debounce_ms=40),
    )

    try:
        await orch.ingest_message(
            ChatMessage(
                id="m_gm",
                chat_id="c_gate",
                sender_id="u_dan",
                sender_name="Dan",
                text="good morning chat",
            )
        )
        orch.ingest_message_background(
            ChatMessage(
                id="m_coffee",
                chat_id="c_gate",
                sender_id="u_bob",
                sender_name="Bob",
                text="grabbing coffee brb",
            )
        )

        # Zero router calls, zero debounce buffers, zero chat route locks acquired.
        assert llm.route_calls == []
        assert orch._debounce_buffers == {}
        assert "c_gate" not in orch._chat_route_locks
        assert [m.id for m in orch.router.recent_messages("c_gate")] == ["m_gm", "m_coffee"]

        skipped = [e for e in orch.events.history("c_gate") if e.event_type == "mention_gate_skipped"]
        assert len(skipped) == 2
        assert skipped[0].payload == {
            "message_id": "m_gm",
            "sender_id": "u_dan",
            "reason": "missing_mention",
        }
        assert skipped[1].payload == {
            "message_id": "m_coffee",
            "sender_id": "u_bob",
            "reason": "missing_mention",
        }

        summary = orch.get_analytics("c_gate")
        assert summary["funnel"]["mention_gate_skipped"] == 2
        assert summary["llm_savings"]["total_estimated_llm_calls_saved"] == 0

        # Subsequent @castle query sees the un-mentioned room chatter in recent_messages!
        await orch.ingest_message(
            ChatMessage(
                id="m_ask",
                chat_id="c_gate",
                sender_id="u_alice",
                sender_name="Alice",
                text="hey @castle check NVDA",
            )
        )
        await orch.wait_idle()
        assert len(llm.route_calls) == 1
        assert seen_recent_ids == [["m_gm", "m_coffee"]]
    finally:
        await orch.shutdown()


async def test_mention_gate_token_boundaries_reject_email_and_prefix_and_accept_case_insensitive() -> None:
    llm = ScriptedLLMClient(
        lambda msg, _r, _h: RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.DIRECT_REPLY,
                    direct_reply_text=msg.id,
                    reason="Matched wake-word",
                )
            ]
        ),
        lambda *_: LLMTurnResponse(text="unused"),
    )
    orch = ChatOrchestrator(
        llm_client=llm,
        market_client=FakeMarketDataClient(),
        settings=_settings(debounce_ms=0),
    )

    try:
        for bad_id, bad_text in (
            ("m_email", "send deck to foo@castle.com please"),
            ("m_email_cap", "cc user@Castle.io on that"),
            ("m_prefix", "asking @castlerock about semis"),
            ("m_underscore", "ping @castle_bot"),
            ("m_bare", "castle looks fast today"),
        ):
            await orch.ingest_message(
                ChatMessage(
                    id=bad_id,
                    chat_id="c_bound",
                    sender_id="u_dan",
                    sender_name="Dan",
                    text=bad_text,
                )
            )

        assert llm.route_calls == []
        assert len(
            [e for e in orch.events.history("c_bound") if e.event_type == "mention_gate_skipped"]
        ) == 5

        for good_id, good_text in (
            ("m_cap", "@Castle check NVDA"),
            ("m_upper_comma", "@CASTLE, also add AMD"),
            ("m_parens", "quick check (@castle) on AAPL?"),
        ):
            await orch.ingest_message(
                ChatMessage(
                    id=good_id,
                    chat_id="c_bound",
                    sender_id="u_alice",
                    sender_name="Alice",
                    text=good_text,
                )
            )
        await orch.wait_idle()

        assert [call[0].id for call in llm.route_calls] == ["m_cap", "m_upper_comma", "m_parens"]
    finally:
        await orch.shutdown()


async def test_mention_gate_coalesces_rapid_trailing_line_from_same_sender_only() -> None:
    llm = ScriptedLLMClient(
        lambda msg, _r, _h: RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.DIRECT_REPLY,
                    direct_reply_text=msg.text,
                    reason="Coalesced @castle burst",
                )
            ]
        ),
        lambda *_: LLMTurnResponse(text="unused"),
    )
    orch = ChatOrchestrator(
        llm_client=llm,
        market_client=FakeMarketDataClient(),
        settings=_settings(debounce_ms=45),
    )

    try:
        # Alice opens an @castle debounce buffer, then sends a rapid trailing line without @castle.
        await orch.ingest_message(
            ChatMessage(
                id="m_a1",
                chat_id="c_burst",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle compare NVDA",
            )
        )
        # Bob sends un-mentioned banter during Alice's open window -> Bob has no buffer so Bob is gated.
        await orch.ingest_message(
            ChatMessage(
                id="m_bob_banter",
                chat_id="c_burst",
                sender_id="u_bob",
                sender_name="Bob",
                text="wild tape today",
            )
        )
        await orch.ingest_message(
            ChatMessage(
                id="m_a2",
                chat_id="c_burst",
                sender_id="u_alice",
                sender_name="Alice",
                text="and AMD 30d vol too",
            )
        )
        await orch.wait_idle()

        assert len(llm.route_calls) == 1
        assert llm.route_calls[0][0].text == "@castle compare NVDA\nand AMD 30d vol too"
        skipped = [e for e in orch.events.history("c_burst") if e.event_type == "mention_gate_skipped"]
        assert len(skipped) == 1
        assert skipped[0].payload["message_id"] == "m_bob_banter"
    finally:
        await orch.shutdown()


async def test_require_mention_false_bypasses_gate_and_castle_nvm_keeps_ignore_fallback() -> None:
    defaults = OrchestratorSettings(_env_file=None)
    assert defaults.debounce_ms == 500
    assert defaults.bot_mention == "@castle"
    assert defaults.require_mention is True

    def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        if "nvm" in msg.text.lower():
            return RouterDecision(
                actions=[RouterAction(action=RouterActionType.IGNORE, reason="False-alarm mention")]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.DIRECT_REPLY,
                    direct_reply_text=f"Handled: {msg.text}",
                    reason="Un-gated route",
                )
            ]
        )

    llm_ungated = ScriptedLLMClient(route_handler, lambda *_: LLMTurnResponse(text="unused"))
    orch_ungated = ChatOrchestrator(
        llm_client=llm_ungated,
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(debounce_ms=0, require_mention=False),
    )

    llm_gated = ScriptedLLMClient(route_handler, lambda *_: LLMTurnResponse(text="unused"))
    orch_gated = ChatOrchestrator(
        llm_client=llm_gated,
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(debounce_ms=0, require_mention=True),
    )

    try:
        await orch_ungated.ingest_message(
            ChatMessage(
                id="m_no_mention",
                chat_id="c_off",
                sender_id="u_alice",
                sender_name="Alice",
                text="Check NVDA without mention",
            )
        )
        await orch_ungated.wait_idle()
        assert len(llm_ungated.route_calls) == 1
        assert [m.text for m in orch_ungated.get_chat_outbound("c_off")] == [
            "Handled: Check NVDA without mention"
        ]
        assert not [
            e for e in orch_ungated.events.history("c_off") if e.event_type == "mention_gate_skipped"
        ]

        await orch_gated.ingest_message(
            ChatMessage(
                id="m_nvm",
                chat_id="c_on",
                sender_id="u_alice",
                sender_name="Alice",
                text="@castle nvm",
            )
        )
        await orch_gated.wait_idle()
        assert len(llm_gated.route_calls) == 1
        assert orch_gated.get_chat_outbound("c_on") == []
        ignored = [e for e in orch_gated.events.history("c_on") if e.event_type == "router_ignored"]
        assert len(ignored) == 1
    finally:
        await orch_ungated.shutdown()
        await orch_gated.shutdown()
