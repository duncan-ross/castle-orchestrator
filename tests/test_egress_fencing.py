"""Deterministic tests for EgressSequencer revision fencing and causal barriers."""

import asyncio

import pytest

from castle_orchestrator.engine.egress import EgressSequencer
from castle_orchestrator.events import EventBus
from castle_orchestrator.models import OutboundMessage


def _msg(chat_id: str, task_id: str, rev: int, text: str) -> OutboundMessage:
    return OutboundMessage(
        chat_id=chat_id,
        task_id=task_id,
        revision=rev,
        reply_to_message_id="msg_1",
        target_sender_name="Alice",
        text=text,
    )


async def test_stale_revision_commit_is_fenced_and_does_not_advance_seq() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus)
    egress.register_task("chat_1", "task_A", initial_revision=1)

    # Concurrent amendment arrives and bumps revision to 2 before rev=1 commits.
    new_rev = egress.bump_revision("task_A")
    assert new_rev == 2

    stale_res = await egress.try_commit("task_A", 1, _msg("chat_1", "task_A", 1, "stale draft"))
    assert not stale_res.accepted
    assert stale_res.reason == "stale_revision"
    assert egress.get_outbound("chat_1") == []

    fresh_res = await egress.try_commit("task_A", 2, _msg("chat_1", "task_A", 2, "fresh draft"))
    assert fresh_res.accepted
    assert fresh_res.chat_seq == 1
    assert len(egress.get_outbound("chat_1")) == 1
    assert egress.get_outbound("chat_1")[0].text == "fresh draft"


async def test_non_hol_delivery_and_causal_barrier() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus)
    egress.register_task("chat_1", "task_slow_A")
    egress.register_task("chat_1", "task_fast_B")
    egress.register_task("chat_1", "task_dep_C")

    # task_dep_C depends on task_slow_A; task_fast_B is completely independent.
    c_task = asyncio.create_task(
        egress.try_commit(
            "task_dep_C",
            1,
            _msg("chat_1", "task_dep_C", 1, "C after A"),
            depends_on=["task_slow_A"],
        )
    )
    await asyncio.sleep(0.01)

    # Fast independent task B commits immediately without waiting for A (no HoL blocking).
    b_res = await egress.try_commit("task_fast_B", 1, _msg("chat_1", "task_fast_B", 1, "B fast"))
    assert b_res.accepted
    assert b_res.chat_seq == 1
    assert not c_task.done()

    # Slow task A finishes -> commits as seq 2, then unblocks C -> commits as seq 3.
    a_res = await egress.try_commit("task_slow_A", 1, _msg("chat_1", "task_slow_A", 1, "A slow"))
    assert a_res.accepted
    assert a_res.chat_seq == 2

    c_res = await c_task
    assert c_res.accepted
    assert c_res.chat_seq == 3

    texts = [m.text for m in egress.get_outbound("chat_1")]
    assert texts == ["B fast", "A slow", "C after A"]


async def test_on_commit_exception_does_not_fail_committed_message() -> None:
    bus = EventBus()

    def broken_callback(_msg: OutboundMessage) -> None:
        raise RuntimeError("Sync hook failed")

    egress = EgressSequencer(bus, on_commit=broken_callback)
    egress.register_task("chat_1", "task_A")

    res = await egress.try_commit("task_A", 1, _msg("chat_1", "task_A", 1, "Delivered"))
    assert res.accepted
    assert res.chat_seq == 1
    assert egress._fences["task_A"].done_event.is_set()
    assert [m.text for m in egress.get_outbound("chat_1")] == ["Delivered"]

    failures = [e for e in bus.history("chat_1") if e.event_type == "egress_on_commit_failed"]
    assert len(failures) == 1
    assert failures[0].payload["error"] == "Sync hook failed"


async def test_dependency_wait_timeout_emits_event_and_commits_gracefully() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus, dependency_timeout_seconds=0.03)
    egress.register_task("chat_1", "task_stuck_A")
    egress.register_task("chat_1", "task_B")

    res = await egress.try_commit(
        "task_B",
        1,
        _msg("chat_1", "task_B", 1, "B proceeds after timeout"),
        depends_on=["task_stuck_A"],
    )
    assert res.accepted
    assert res.chat_seq == 1
    timeouts = [e for e in bus.history("chat_1") if e.event_type == "egress_dependency_timeout"]
    assert len(timeouts) == 1
    assert timeouts[0].payload["dependency_task_id"] == "task_stuck_A"


async def test_chat_id_mismatch_raises_value_error() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus)
    egress.register_task("chat_1", "task_A")

    with pytest.raises(ValueError, match="Chat mismatch"):
        await egress.try_commit("task_A", 1, _msg("chat_wrong", "task_A", 1, "Bad chat"))

    assert egress.get_outbound("chat_1") == []
    assert egress.get_outbound("chat_wrong") == []


async def test_unknown_dependency_emits_telemetry_and_latest_revision_returns_none() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus)
    assert egress.latest_revision("missing_task") is None

    egress.register_task("chat_1", "task_A")
    assert egress.latest_revision("task_A") == 1

    res = await egress.try_commit(
        "task_A",
        1,
        _msg("chat_1", "task_A", 1, "Proceeds"),
        depends_on=["ghost_dep"],
    )
    assert res.accepted
    unknown_evts = [e for e in bus.history("chat_1") if e.event_type == "egress_unknown_dependency"]
    assert len(unknown_evts) == 1
    assert unknown_evts[0].payload["dependency_task_id"] == "ghost_dep"

    egress.evict_task("task_A")
    assert egress.latest_revision("task_A") is None


async def test_outbound_bounded_and_get_outbound_does_not_allocate_unknown_chat() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus, max_outbound_per_chat=3, max_tracked_chats=2)

    assert egress.get_outbound("never_seen") == []
    assert "never_seen" not in egress._chats

    for i in range(1, 6):
        tid = f"t_{i}"
        egress.register_task("chat_1", tid)
        await egress.try_commit(tid, 1, _msg("chat_1", tid, 1, f"msg {i}"))

    retained = egress.get_outbound("chat_1")
    assert [m.text for m in retained] == ["msg 3", "msg 4", "msg 5"]
    assert [m.chat_seq for m in retained] == [3, 4, 5]

    # Verify max_tracked_chats LRU evicts oldest idle chat.
    egress.register_task("chat_2", "t_c2")
    await egress.try_commit("t_c2", 1, _msg("chat_2", "t_c2", 1, "c2"))
    egress.register_task("chat_3", "t_c3")
    await egress.try_commit("t_c3", 1, _msg("chat_3", "t_c3", 1, "c3"))

    assert "chat_1" not in egress._chats
    assert set(egress._chats.keys()) == {"chat_2", "chat_3"}


async def test_duplicate_revision_commit_rejected_as_already_committed() -> None:
    bus = EventBus()
    egress = EgressSequencer(bus)
    egress.register_task("chat_1", "task_A")

    first = await egress.try_commit("task_A", 1, _msg("chat_1", "task_A", 1, "First"))
    second = await egress.try_commit("task_A", 1, _msg("chat_1", "task_A", 1, "Duplicate"))

    assert first.accepted
    assert not second.accepted
    assert second.reason == "already_committed"
    assert len(egress.get_outbound("chat_1")) == 1
