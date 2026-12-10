"""Deterministic tests for EventBus per-chat isolation, deep copy, seq, and drops."""

from castle_orchestrator.events import EventBus


def test_emit_deep_copies_payload_against_later_mutation() -> None:
    bus = EventBus()
    live_tickers = ["NVDA"]
    ev = bus.emit("task_started", "c1", task_id="t1", payload={"tickers": live_tickers})

    live_tickers.append("AMD")
    assert ev.payload["tickers"] == ["NVDA"]
    assert bus.history("c1")[0].payload["tickers"] == ["NVDA"]


def test_per_chat_ring_buffers_isolate_quiet_chat_from_noisy_chat() -> None:
    bus = EventBus(max_history_per_chat=10)
    bus.emit("quiet_evt", "chat_quiet", payload={"msg": "first"})

    for i in range(50):
        bus.emit("noisy_evt", "chat_noisy", payload={"i": i})

    quiet_hist = bus.history("chat_quiet")
    noisy_hist = bus.history("chat_noisy")
    assert len(quiet_hist) == 1
    assert quiet_hist[0].seq == 1
    assert quiet_hist[0].payload["msg"] == "first"

    assert len(noisy_hist) == 10
    assert [e.seq for e in noisy_hist] == list(range(41, 51))


async def test_slow_subscriber_drops_increment_counter_and_preserve_seq_gap_visibility() -> None:
    bus = EventBus()
    async with bus.subscribe(chat_id="c1", maxsize=2) as queue:
        bus.emit("e1", "c1")
        bus.emit("e2", "c1")
        bus.emit("e3", "c1")

        assert bus.dropped_events == 1
        delivered = [queue.get_nowait(), queue.get_nowait()]
        assert [e.seq for e in delivered] == [2, 3]
        assert [e.event_type for e in delivered] == ["e2", "e3"]


def test_lru_and_evict_chat_bound_tracked_chats() -> None:
    bus = EventBus(max_history_per_chat=10, max_tracked_chats=2)
    bus.emit("e", "c1")
    bus.emit("e", "c2")
    # Touch c1 so c2 becomes LRU.
    bus.emit("e", "c1")
    bus.emit("e", "c3")

    assert bus.history("c2") == []
    assert [e.seq for e in bus.history("c1")] == [1, 2]
    assert [e.seq for e in bus.history("c3")] == [1]

    bus.evict_chat("c1")
    assert bus.history("c1") == []
