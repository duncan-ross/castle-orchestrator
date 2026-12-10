"""Deterministic unit and integration tests for IngressRouter hardening."""

import asyncio
from typing import Any

from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.orchestrator import ChatOrchestrator
from castle_orchestrator.engine.router import IngressRouter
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
from castle_orchestrator.providers.claude import build_router_prompt
from castle_orchestrator.providers.mock import FakeMarketDataClient, ScriptedLLMClient


async def test_router_timeout_and_error_return_safe_fallback_and_preserve_history() -> None:
    events = EventBus()

    async def route_handler(
        msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        if msg.id == "m_err":
            raise ValueError("Simulated schema validation failure")
        await asyncio.sleep(0.2)
        return RouterDecision(
            actions=[RouterAction(action=RouterActionType.IGNORE, reason="unreachable")]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    llm = ScriptedLLMClient(route_handler, worker_handler)
    router = IngressRouter(llm, history_window=10, event_bus=events, timeout_seconds=0.03)

    m_err = ChatMessage(id="m_err", chat_id="c1", sender_id="u1", sender_name="Alice", text="AAPL?")
    d_err = await router.route(m_err, [])
    assert d_err.actions[0].action == RouterActionType.DIRECT_REPLY
    assert "try again" in (d_err.actions[0].direct_reply_text or "").lower()

    m_timeout = ChatMessage(
        id="m_to", chat_id="c1", sender_id="u1", sender_name="Alice", text="NVDA?"
    )
    d_to = await router.route(m_timeout, [])
    assert d_to.actions[0].action == RouterActionType.DIRECT_REPLY
    assert "TimeoutError" in d_to.actions[0].reason

    # Both messages were preserved in history despite routing failures.
    assert [m.id for m in router.recent_messages("c1")] == ["m_err", "m_to"]
    failed = [e for e in events.history("c1") if e.event_type == "router_failed"]
    assert len(failed) == 2
    assert failed[0].payload["error_type"] == "ValueError"
    assert failed[1].payload["error_type"] == "TimeoutError"


async def test_arrival_order_preserved_under_out_of_order_route_completion() -> None:
    snapshots: dict[str, list[str]] = {}
    a_entered = asyncio.Event()
    release_a = asyncio.Event()

    async def route_handler(
        msg: ChatMessage, recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        snapshots[msg.id] = [m.id for m in recent]
        if msg.id == "m_a":
            a_entered.set()
            await release_a.wait()
        return RouterDecision(
            actions=[RouterAction(action=RouterActionType.IGNORE, reason="ok")]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    router = IngressRouter(ScriptedLLMClient(route_handler, worker_handler))
    msg_a = ChatMessage(id="m_a", chat_id="c1", sender_id="u1", sender_name="Alice", text="first")
    msg_b = ChatMessage(id="m_b", chat_id="c1", sender_id="u2", sender_name="Bob", text="second")

    task_a = asyncio.create_task(router.route(msg_a, []))
    await asyncio.wait_for(a_entered.wait(), timeout=1.0)
    # B arrives after A, finishes before A.
    await router.route(msg_b, [])
    release_a.set()
    await task_a

    # Arrival order [m_a, m_b] is preserved, and neither snapshot includes itself.
    assert [m.id for m in router.recent_messages("c1")] == ["m_a", "m_b"]
    assert snapshots["m_a"] == []
    assert snapshots["m_b"] == ["m_a"]


async def test_outbound_worker_and_direct_replies_recorded_in_router_history() -> None:
    seen_histories: list[list[tuple[str, str]]] = []

    def route_handler(
        msg: ChatMessage, recent: list[ChatMessage], handles: list[TaskHandle]
    ) -> RouterDecision:
        seen_histories.append([(m.sender_id, m.text) for m in recent])
        if msg.text == "@castle hi":
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.DIRECT_REPLY,
                        direct_reply_text="Hey! Ask me about any ticker.",
                        reason="Greeting",
                    )
                ]
            )
        if msg.text == "@castle yes":
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.EXTEND_TASK,
                        target_task_id=handles[0].task_id,
                        prompt="Compare NVDA vs AMD",
                        tickers=["AMD"],
                        reason="Follow up on assistant offer",
                    )
                ]
            )
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="AAPL check",
                    tickers=["AAPL"],
                    prompt=msg.text,
                    reason="Initial lookup",
                )
            ]
        )

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if len(messages) == 1:
            return LLMTurnResponse(text="AAPL is up 3%; want a comparison?")
        return LLMTurnResponse(text="Compared AAPL vs AMD.")

    orch = ChatOrchestrator(
        llm_client=ScriptedLLMClient(route_handler, worker_handler),
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(debounce_ms=0),
    )

    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c1", sender_id="u1", sender_name="Alice", text="@castle hi")
        )
        await orch.wait_idle()

        await orch.ingest_message(
            ChatMessage(id="m2", chat_id="c1", sender_id="u1", sender_name="Alice", text="@castle AAPL?")
        )
        await orch.wait_idle()

        await orch.ingest_message(
            ChatMessage(id="m3", chat_id="c1", sender_id="u1", sender_name="Alice", text="@castle yes")
        )
        await orch.wait_idle()

        # By turn 3 ("yes"), both the direct reply and the worker's prompt are in router history!
        turn3_history = seen_histories[2]
        assert ("assistant", "Hey! Ask me about any ticker.") in turn3_history
        assert ("assistant", "AAPL is up 3%; want a comparison?") in turn3_history
    finally:
        await orch.shutdown()


async def test_debounced_burst_preserves_individual_message_ids_and_links_handle() -> None:
    burst_snapshots: list[list[str]] = []

    def route_handler(
        msg: ChatMessage, recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        burst_snapshots.append([m.id for m in recent])
        return RouterDecision(
            actions=[
                RouterAction(
                    action=RouterActionType.NEW_TASK,
                    topic="NVDA + AMD",
                    tickers=["NVDA", "AMD"],
                    prompt=msg.text,
                    reason="Coalesced burst",
                )
            ]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="Done NVDA & AMD.")

    orch = ChatOrchestrator(
        llm_client=ScriptedLLMClient(route_handler, worker_handler),
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(debounce_ms=30),
    )

    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c1", sender_id="u1", sender_name="Alice", text="hey @castle")
        )
        await orch.ingest_message(
            ChatMessage(id="m2", chat_id="c1", sender_id="u1", sender_name="Alice", text="check NVDA")
        )
        await orch.ingest_message(
            ChatMessage(id="m3", chat_id="c1", sender_id="u1", sender_name="Alice", text="and AMD")
        )
        await orch.wait_idle()

        # All 3 raw IDs were excluded from that burst's own snapshot, yet remain individually in history.
        assert burst_snapshots == [[]]
        history_ids = [m.id for m in orch.router.recent_messages("c1")]
        assert history_ids[:3] == ["m1", "m2", "m3"]

        handle = orch.get_task_handles("c1")[0]
        assert {"m1", "m2", "m3"}.issubset(set(handle.related_message_ids))
        assert handle.last_outbound_message_id is not None
        assert handle.last_outbound_message_id in handle.related_message_ids
    finally:
        await orch.shutdown()


def test_claude_router_prompt_exposes_reply_to_and_task_message_ids() -> None:
    recent = [
        ChatMessage(id="m1", chat_id="c1", sender_id="u1", sender_name="Alice", text="Check NVDA"),
        ChatMessage(
            id="out_1",
            chat_id="c1",
            sender_id="assistant",
            sender_name="Castle",
            text="NVDA $151.72",
            reply_to_message_id="m1",
        ),
    ]
    handles = [
        TaskHandle(
            task_id="task_1",
            chat_id="c1",
            owner_id="u1",
            owner_name="Alice",
            origin_message_id="m1",
            last_outbound_message_id="out_1",
            related_message_ids=["m1", "out_1"],
            status=TaskStatus.COMPLETED,
            topic="NVDA",
            tickers=["NVDA"],
            summary="NVDA $151.72",
        )
    ]
    incoming = ChatMessage(
        id="m2",
        chat_id="c1",
        sender_id="u1",
        sender_name="Alice",
        text="now compare to AMD",
        reply_to_message_id="out_1",
    )

    prompt = build_router_prompt(incoming, recent, handles)
    assert '"reply_to_message_id": "m1"' in prompt
    assert '"origin_message_id": "m1"' in prompt
    assert '"last_outbound_message_id": "out_1"' in prompt
    assert '"related_message_ids": [' in prompt


async def test_router_lru_evicts_excess_chats_and_gc_cleans_idle_chat() -> None:
    def route_handler(
        _msg: ChatMessage, _recent: list[ChatMessage], _handles: list[TaskHandle]
    ) -> RouterDecision:
        return RouterDecision(
            actions=[RouterAction(action=RouterActionType.IGNORE, reason="ok")]
        )

    def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(text="unused")

    router = IngressRouter(ScriptedLLMClient(route_handler, worker_handler), max_tracked_chats=2)
    await router.route(ChatMessage(id="1", chat_id="c1", sender_id="u1", sender_name="A", text="hi"), [])
    await router.route(ChatMessage(id="2", chat_id="c2", sender_id="u1", sender_name="A", text="hi"), [])
    # Touch c1 so c2 becomes LRU.
    await router.route(ChatMessage(id="3", chat_id="c1", sender_id="u1", sender_name="A", text="hi2"), [])
    await router.route(ChatMessage(id="4", chat_id="c3", sender_id="u1", sender_name="A", text="hi"), [])

    assert router.recent_messages("c2") == []
    assert [m.id for m in router.recent_messages("c1")] == ["1", "3"]
    assert [m.id for m in router.recent_messages("c3")] == ["4"]

    # Also verify orchestrator gc_stale_state evicts router history when chat becomes empty.
    orch = ChatOrchestrator(
        llm_client=ScriptedLLMClient(
            lambda m, _r, _h: RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.NEW_TASK,
                        topic="q",
                        prompt=m.text,
                        reason="task",
                    )
                ]
            ),
            worker_handler,
        ),
        market_client=FakeMarketDataClient(),
        settings=OrchestratorSettings(debounce_ms=0, warm_worker_ttl_seconds=-1.0),
    )
    try:
        await orch.ingest_message(
            ChatMessage(id="m1", chat_id="c_gc", sender_id="u1", sender_name="Alice", text="@castle hi")
        )
        await orch.wait_idle()
        evicted = orch.gc_stale_state()
        assert evicted == 1
        assert orch.router.recent_messages("c_gc") == []
    finally:
        await orch.shutdown()
