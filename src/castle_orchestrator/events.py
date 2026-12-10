"""Synchronous telemetry event bus with per-chat bounded ring buffers and live subscribers.

Security note: telemetry payloads may include raw user text, tool arguments,
and peer-query snippets. When exposed over HTTP/WebSockets, endpoints must
enforce per-chat authentication/authorization before subscribing or replaying.
"""

from __future__ import annotations

import asyncio
import copy
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from castle_orchestrator.models import TelemetryEvent


class EventBus:
    """In-memory pub/sub event bus for orchestrator telemetry."""

    def __init__(
        self,
        max_history_per_chat: int = 200,
        *,
        max_tracked_chats: int = 500,
        on_emit: Callable[[TelemetryEvent], None] | None = None,
    ) -> None:
        self._max_history_per_chat = max(1, max_history_per_chat)
        self._max_tracked_chats = max(1, max_tracked_chats)
        self._on_emit = on_emit
        self._history_by_chat: OrderedDict[str, deque[TelemetryEvent]] = OrderedDict()
        self._seq_by_chat: dict[str, int] = {}
        self._subscribers: dict[int, tuple[str | None, asyncio.Queue[TelemetryEvent]]] = {}
        self._next_sub_id = 0
        self.dropped_events: int = 0

    def emit(
        self,
        event_type: str,
        chat_id: str,
        *,
        task_id: str | None = None,
        revision: int | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        """Synchronously record an event with a defensive payload copy and broadcast it.

        Must remain synchronous (no `await`) so state transitions cannot suspend
        between updating in-memory state and emitting the corresponding event.
        """
        seq = self._seq_by_chat.get(chat_id, 0) + 1
        self._seq_by_chat[chat_id] = seq

        event = TelemetryEvent(
            seq=seq,
            event_type=event_type,
            chat_id=chat_id,
            task_id=task_id,
            revision=revision,
            payload=copy.deepcopy(payload) if payload is not None else {},
        )

        buf = self._history_by_chat.get(chat_id)
        if buf is None:
            buf = deque(maxlen=self._max_history_per_chat)
            self._history_by_chat[chat_id] = buf
        else:
            self._history_by_chat.move_to_end(chat_id)
        buf.append(event)

        if self._on_emit is not None:
            try:
                self._on_emit(event)
            except Exception:  # noqa: BLE001 - synchronous analytics hook must not break emit
                pass

        while len(self._history_by_chat) > self._max_tracked_chats:
            evicted_chat, _ = self._history_by_chat.popitem(last=False)
            self._seq_by_chat.pop(evicted_chat, None)

        for sub_chat_id, queue in list(self._subscribers.values()):
            if sub_chat_id is None or sub_chat_id == chat_id:
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    # Drop oldest buffered frame for slow consumer rather than blocking engine.
                    self.dropped_events += 1
                    try:
                        queue.get_nowait()
                        queue.put_nowait(event)
                    except asyncio.QueueEmpty:
                        pass
        return event

    def history(self, chat_id: str | None = None) -> list[TelemetryEvent]:
        """Return buffered telemetry events in O(1) per chat, or merged across chats."""
        if chat_id is not None:
            buf = self._history_by_chat.get(chat_id)
            return list(buf) if buf is not None else []

        combined = [ev for buf in self._history_by_chat.values() for ev in buf]
        combined.sort(key=lambda ev: (ev.timestamp, ev.seq))
        return combined

    def evict_chat(self, chat_id: str) -> None:
        """Reclaim buffered telemetry history and sequence state for an idle chat."""
        self._history_by_chat.pop(chat_id, None)
        self._seq_by_chat.pop(chat_id, None)

    def clear_chat_history(self, chat_id: str) -> None:
        """Clear buffered history for a chat while keeping its monotonic WS seq intact."""
        self._history_by_chat.pop(chat_id, None)

    @asynccontextmanager
    async def subscribe(
        self,
        chat_id: str | None = None,
        maxsize: int = 256,
    ) -> AsyncIterator[asyncio.Queue[TelemetryEvent]]:
        """Subscribe to live telemetry events for a specific chat or all chats."""
        sub_id = self._next_sub_id
        self._next_sub_id += 1
        queue: asyncio.Queue[TelemetryEvent] = asyncio.Queue(maxsize=maxsize)
        self._subscribers[sub_id] = (chat_id, queue)
        try:
            yield queue
        finally:
            self._subscribers.pop(sub_id, None)
