"""Deterministic tests for TaskWorker lifecycle, concurrency, and error isolation."""

import asyncio
from contextlib import suppress
from typing import Any

import pytest

from castle_orchestrator.engine.egress import EgressSequencer
from castle_orchestrator.engine.peer_directory import PeerContextDirectory
from castle_orchestrator.engine.worker import TaskWorker
from castle_orchestrator.events import EventBus
from castle_orchestrator.models import (
    Amendment,
    AmendmentKind,
    ChatMessage,
    TaskHandle,
    TaskStatus,
)
from castle_orchestrator.providers.base import LLMTurnResponse, ToolCall, ToolSpec
from castle_orchestrator.providers.mock import FakeMarketDataClient, ScriptedLLMClient
from castle_orchestrator.tools.market_tools import ToolRegistry
from castle_orchestrator.tools.single_flight import SingleFlightCache


def _make_worker(
    *,
    task_id: str,
    llm: ScriptedLLMClient,
    egress: EgressSequencer,
    events: EventBus,
    peers: PeerContextDirectory,
    tools: ToolRegistry,
    global_sem: asyncio.Semaphore,
    chat_sem: asyncio.Semaphore,
    tickers: list[str] | None = None,
    depends_on: list[str] | None = None,
    max_steps: int = 6,
    owner_id: str = "u_alice",
    owner_name: str = "Alice",
) -> TaskWorker:
    egress.register_task("c1", task_id, initial_revision=1)
    handle = TaskHandle(
        task_id=task_id,
        chat_id="c1",
        owner_id=owner_id,
        owner_name=owner_name,
        origin_message_id=f"msg_{task_id}",
        related_message_ids=[f"msg_{task_id}"],
        status=TaskStatus.QUEUED,
        revision=1,
        topic=f"Topic {task_id}",
        tickers=tickers or ["NVDA"],
        depends_on=depends_on or [],
    )
    return TaskWorker(
        handle=handle,
        initial_prompt=f"Analyze {task_id}",
        llm_client=llm,
        tool_registry=tools,
        egress=egress,
        peer_directory=peers,
        event_bus=events,
        global_semaphore=global_sem,
        chat_semaphore=chat_sem,
        max_steps=max_steps,
    )


async def test_amendment_arriving_during_commit_emit_is_not_lost() -> None:
    events = EventBus()
    peers = PeerContextDirectory(events)
    injected = False
    worker_ref: dict[str, TaskWorker] = {}

    class HookedEgress(EgressSequencer):
        async def try_commit(self, task_id, expected_revision, message, depends_on=None):
            res = await super().try_commit(task_id, expected_revision, message, depends_on=depends_on)
            nonlocal injected
            if res.accepted and expected_revision == 1 and not injected:
                injected = True
                # Simulate orchestrator bumping revision and submitting an amendment
                # while egress_committed / post-commit awaits yield control.
                new_rev = self.bump_revision(task_id)
                worker_ref["w"].submit_amendment(
                    Amendment(
                        message_id="m_amd",
                        sender_id="u_alice",
                        sender_name="Alice",
                        text="also add AMD",
                        kind=AmendmentKind.ADDITIVE,
                        revision=new_rev,
                        tickers=["AMD"],
                    )
                )
            return res

    egress = HookedEgress(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if len(messages) == 1:
            return LLMTurnResponse(text="Rev 1 draft")
        return LLMTurnResponse(text="Rev 2 draft with AMD")

    llm = ScriptedLLMClient(lambda *_: None, worker_handler)  # type: ignore[arg-type]
    w = _make_worker(
        task_id="task_1",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(4),
        chat_sem=asyncio.Semaphore(4),
    )
    worker_ref["w"] = w

    await w.start()

    assert w.handle.status == TaskStatus.COMPLETED
    assert w.handle.revision == 2
    assert egress._fences["task_1"].done_event.is_set()
    outbound = egress.get_outbound("c1")
    assert [m.text for m in outbound] == ["Rev 1 draft", "Rev 2 draft with AMD"]


async def test_external_cancel_cancels_inner_work_task() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    inner_started = asyncio.Event()
    inner_cancelled = asyncio.Event()

    async def worker_handler(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        inner_started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            inner_cancelled.set()
            raise
        return LLMTurnResponse(text="unreachable")

    llm = ScriptedLLMClient(lambda *_: None, worker_handler)  # type: ignore[arg-type]
    w = _make_worker(
        task_id="task_ext_cancel",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(4),
        chat_sem=asyncio.Semaphore(4),
    )

    task = w.start()
    await asyncio.wait_for(inner_started.wait(), timeout=1.0)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task

    await asyncio.wait_for(inner_cancelled.wait(), timeout=1.0)
    assert w.handle.status == TaskStatus.CANCELLED


async def test_pivot_replaces_tickers_and_updates_owner() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    step_started = asyncio.Event()
    release_step = asyncio.Event()

    async def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if "TSLA" in str(messages[0]["content"]):
            return LLMTurnResponse(text="TSLA summary")
        step_started.set()
        await release_step.wait()
        return LLMTurnResponse(text="NVDA summary")

    llm = ScriptedLLMClient(lambda *_: None, worker_handler)  # type: ignore[arg-type]
    w = _make_worker(
        task_id="task_pivot",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(4),
        chat_sem=asyncio.Semaphore(4),
        tickers=["NVDA"],
        owner_id="u_alice",
        owner_name="Alice",
    )

    task = w.start()
    await asyncio.wait_for(step_started.wait(), timeout=1.0)

    rev2 = egress.bump_revision("task_pivot")
    w.submit_amendment(
        Amendment(
            message_id="m_bob_pivot",
            sender_id="u_bob",
            sender_name="Bob",
            text="scratch NVDA, check TSLA instead",
            kind=AmendmentKind.PIVOT,
            revision=rev2,
            tickers=["TSLA"],
        )
    )
    await asyncio.wait_for(task, timeout=2.0)

    assert w.handle.status == TaskStatus.COMPLETED
    assert w.handle.tickers == ["TSLA"]
    assert w.handle.owner_id == "u_bob"
    assert w.handle.owner_name == "Bob"
    assert egress.get_outbound("c1")[0].target_sender_name == "Bob"


async def test_dependent_task_releases_semaphores_and_does_not_deadlock_single_slot_chat() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    # Single slot for BOTH chat and global!
    global_sem = asyncio.Semaphore(1)
    chat_sem = asyncio.Semaphore(1)

    def worker_handler(
        sys_prompt: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if "Current task_id: task_B" in sys_prompt:
            return LLMTurnResponse(text="B answer")
        return LLMTurnResponse(text="A answer")

    llm = ScriptedLLMClient(lambda *_: None, worker_handler)  # type: ignore[arg-type]
    w_a = _make_worker(
        task_id="task_A",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=global_sem,
        chat_sem=chat_sem,
    )
    w_b = _make_worker(
        task_id="task_B",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=global_sem,
        chat_sem=chat_sem,
        depends_on=["task_A"],
    )

    # Start dependent task B FIRST so B acquires and finishes drafting before A runs.
    t_b = w_b.start()
    await asyncio.sleep(0.01)
    t_a = w_a.start()

    await asyncio.wait_for(asyncio.gather(t_a, t_b), timeout=2.0)
    assert [m.text for m in egress.get_outbound("c1")] == ["A answer", "B answer"]


async def test_dependency_wait_is_interruptible_by_cancel() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    egress.register_task("c1", "unresolved_parent", initial_revision=1)
    llm = ScriptedLLMClient(
        lambda *_: None,  # type: ignore[arg-type]
        lambda _s, _m, _t: LLMTurnResponse(text="B draft"),
    )
    w_b = _make_worker(
        task_id="task_wait_cancel",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(2),
        chat_sem=asyncio.Semaphore(2),
        depends_on=["unresolved_parent"],
    )

    task = w_b.start()
    await asyncio.sleep(0.02)
    # Parent never finishes; cancelling B must immediately unblock dependency wait.
    w_b.cancel()
    await asyncio.wait_for(task, timeout=1.0)
    assert w_b.handle.status == TaskStatus.CANCELLED
    assert egress.get_outbound("c1") == []


async def test_tool_exception_returns_is_error_tool_result_so_llm_recovers() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)

    class ExplodingTools(ToolRegistry):
        async def execute(self, name, arguments, *, chat_id, requester_task_id, revision):
            raise RuntimeError("Upstream socket reset")

    tools = ExplodingTools(FakeMarketDataClient(), SingleFlightCache(), events, peers)
    observed_tool_results: list[dict[str, Any]] = []

    def worker_handler(
        _sys: str, messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        if len(messages) == 1:
            return LLMTurnResponse(
                tool_calls=[ToolCall(id="tc1", name="get_prev_close", arguments={"ticker": "NVDA"})],
                stop_reason="tool_use",
            )
        observed_tool_results.extend(messages[-1]["content"])
        return LLMTurnResponse(text="Recovered gracefully despite tool error")

    llm = ScriptedLLMClient(lambda *_: None, worker_handler)  # type: ignore[arg-type]
    w = _make_worker(
        task_id="task_tool_err",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(2),
        chat_sem=asyncio.Semaphore(2),
    )

    await w.start()
    assert w.handle.status == TaskStatus.COMPLETED
    assert len(observed_tool_results) == 1
    assert observed_tool_results[0]["is_error"] is True
    assert "Upstream socket reset" in observed_tool_results[0]["content"]
    assert egress.get_outbound("c1")[0].text == "Recovered gracefully despite tool error"


async def test_max_steps_and_unhandled_exception_emit_failure_reply_and_total_pivot_cap() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    # 1. Repeated pivots cannot bypass max_steps * 3 total step cap.
    def looping_worker(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        return LLMTurnResponse(
            tool_calls=[ToolCall(id="tc", name="get_prev_close", arguments={"ticker": "NVDA"})],
            stop_reason="tool_use",
        )

    w_loop = _make_worker(
        task_id="task_max_steps",
        llm=ScriptedLLMClient(lambda *_: None, looping_worker),  # type: ignore[arg-type]
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(2),
        chat_sem=asyncio.Semaphore(2),
        max_steps=2,
    )
    t_loop = w_loop.start()
    # Submit a pivot mid-way; total steps still capped at 2 * 3 = 6.
    await asyncio.sleep(0.01)
    rev2 = egress.bump_revision("task_max_steps")
    w_loop.submit_amendment(
        Amendment(
            message_id="m_p",
            sender_id="u_alice",
            sender_name="Alice",
            text="pivot",
            kind=AmendmentKind.PIVOT,
            revision=rev2,
            tickers=["AMD"],
        )
    )
    await asyncio.wait_for(t_loop, timeout=2.0)
    assert w_loop.handle.status == TaskStatus.FAILED

    # 2. Unhandled LLM exception emits user-visible failure reply.
    def crashing_worker(
        _sys: str, _messages: list[dict[str, Any]], _tools: list[ToolSpec]
    ) -> LLMTurnResponse:
        raise RuntimeError("LLM crashed")

    w_crash = _make_worker(
        task_id="task_crash",
        llm=ScriptedLLMClient(lambda *_: None, crashing_worker),  # type: ignore[arg-type]
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(2),
        chat_sem=asyncio.Semaphore(2),
    )
    await w_crash.start()
    assert w_crash.handle.status == TaskStatus.FAILED
    outbound = egress.get_outbound("c1")
    assert len(outbound) == 2
    assert "step limit" in outbound[0].text.lower()
    assert "went wrong" in outbound[1].text.lower()


async def test_cancel_before_start_and_extend_rejected_on_cancelled() -> None:
    events = EventBus()
    egress = EgressSequencer(events)
    peers = PeerContextDirectory(events)
    tools = ToolRegistry(FakeMarketDataClient(), SingleFlightCache(), events, peers)

    llm = ScriptedLLMClient(
        lambda *_: None,  # type: ignore[arg-type]
        lambda _s, _m, _t: LLMTurnResponse(text="unused"),
    )
    w = _make_worker(
        task_id="task_pre_cancel",
        llm=llm,
        egress=egress,
        events=events,
        peers=peers,
        tools=tools,
        global_sem=asyncio.Semaphore(2),
        chat_sem=asyncio.Semaphore(2),
    )
    w.cancel()
    await w.start()

    cancelled_evts = [e for e in events.history("c1") if e.event_type == "task_cancelled"]
    assert len(cancelled_evts) == 1

    with pytest.raises(RuntimeError, match="Cannot extend worker"):
        w.extend(
            ChatMessage(id="m_ext", chat_id="c1", sender_id="u1", sender_name="Alice", text="more"),
            "more",
            [],
        )
