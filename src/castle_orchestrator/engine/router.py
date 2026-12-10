"""Thin, low-context IngressRouter that sees only recent chat and compact TaskHandles."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque

from castle_orchestrator.events import EventBus
from castle_orchestrator.models import (
    ChatMessage,
    OutboundMessage,
    RouterAction,
    RouterActionType,
    RouterDecision,
    TaskHandle,
)
from castle_orchestrator.providers.base import LLMClient


class IngressRouter:
    """Routes inbound chat messages without holding raw tool outputs in context."""

    def __init__(
        self,
        llm_client: LLMClient,
        history_window: int = 12,
        *,
        event_bus: EventBus | None = None,
        timeout_seconds: float = 10.0,
        max_tracked_chats: int = 500,
    ) -> None:
        self._llm = llm_client
        self._history_window = history_window
        self._events = event_bus
        self._timeout_seconds = timeout_seconds
        self._max_tracked_chats = max(1, max_tracked_chats)
        self._recent_by_chat: OrderedDict[str, deque[ChatMessage]] = OrderedDict()

    def record_message(self, message: ChatMessage) -> None:
        """Append a message in arrival order to the chat's bounded sliding window."""
        window = self._recent_by_chat.get(message.chat_id)
        if window is None:
            window = deque(maxlen=self._history_window)
            self._recent_by_chat[message.chat_id] = window
        else:
            self._recent_by_chat.move_to_end(message.chat_id)

        if any(existing.id == message.id for existing in window):
            return
        window.append(message)

        while len(self._recent_by_chat) > self._max_tracked_chats:
            self._recent_by_chat.popitem(last=False)

    def record_outbound(self, outbound: OutboundMessage) -> None:
        """Record committed assistant replies so follow-ups like 'yes' have full context."""
        self.record_message(
            ChatMessage(
                id=outbound.id,
                chat_id=outbound.chat_id,
                sender_id="assistant",
                sender_name="Castle",
                text=outbound.text,
                timestamp=outbound.timestamp,
                reply_to_message_id=outbound.reply_to_message_id,
            )
        )

    def evict_chat(self, chat_id: str) -> None:
        """Remove cached sliding window for an idle/reclaimed chat."""
        self._recent_by_chat.pop(chat_id, None)

    def recent_messages(self, chat_id: str) -> list[ChatMessage]:
        """Return recent messages for the given chat."""
        return list(self._recent_by_chat.get(chat_id, ()))

    async def route(
        self,
        message: ChatMessage,
        active_handles: list[TaskHandle],
        *,
        exclude_message_ids: set[str] | None = None,
    ) -> RouterDecision:
        """Classify an incoming message using only recent chat and compact TaskHandles."""
        if exclude_message_ids is None:
            # Standalone callers that didn't pre-record on arrival still get arrival-order recording.
            self.record_message(message)

        excluded = set(exclude_message_ids or ()) | {message.id}
        recent = [m for m in self.recent_messages(message.chat_id) if m.id not in excluded]

        try:
            return await asyncio.wait_for(
                self._llm.route_message(message, recent, active_handles),
                timeout=self._timeout_seconds,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - safe fallback prevents lost messages / silent drops
            if self._events is not None:
                self._events.emit(
                    "router_failed",
                    message.chat_id,
                    payload={
                        "message_id": message.id,
                        "sender_id": message.sender_id,
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                )
            return RouterDecision(
                actions=[
                    RouterAction(
                        action=RouterActionType.DIRECT_REPLY,
                        direct_reply_text="Sorry, I ran into a temporary routing error — please try again.",
                        reason=f"router_fallback:{type(exc).__name__}",
                    )
                ],
                reasoning=f"Fallback direct reply after routing failure ({type(exc).__name__})",
            )
