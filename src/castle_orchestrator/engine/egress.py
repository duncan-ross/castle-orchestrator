"""Per-chat EgressSequencer enforcing causal ordering and atomic revision fencing."""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from castle_orchestrator.events import EventBus
from castle_orchestrator.models import OutboundMessage

logger = logging.getLogger(__name__)


@dataclass
class CommitResult:
    """Outcome of an atomic commit attempt on EgressSequencer."""

    accepted: bool
    reason: str
    chat_seq: int | None = None
    latest_revision: int = 1


@dataclass
class _TaskFenceState:
    chat_id: str
    latest_revision: int = 1
    committed_revision: int = 0
    cancelled: bool = False
    done_event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _ChatEgressState:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    seq: int = 0
    outbound: deque[OutboundMessage] = field(default_factory=deque)


class EgressSequencer:
    """Serializes final message commits per chat with non-HoL causal ordering."""

    def __init__(
        self,
        event_bus: EventBus,
        on_commit: Callable[[OutboundMessage], None] | None = None,
        *,
        dependency_timeout_seconds: float = 30.0,
        max_outbound_per_chat: int = 200,
        max_tracked_chats: int = 500,
    ) -> None:
        self._events = event_bus
        self._on_commit = on_commit
        self._dependency_timeout = dependency_timeout_seconds
        self._max_outbound_per_chat = max(1, max_outbound_per_chat)
        self._max_tracked_chats = max(1, max_tracked_chats)
        self._chats: OrderedDict[str, _ChatEgressState] = OrderedDict()
        self._fences: dict[str, _TaskFenceState] = {}

    def _get_or_create_chat(self, chat_id: str) -> _ChatEgressState:
        state = self._chats.get(chat_id)
        if state is not None:
            self._chats.move_to_end(chat_id)
            return state

        state = _ChatEgressState(outbound=deque(maxlen=self._max_outbound_per_chat))
        self._chats[chat_id] = state
        self._evict_excess_chats()
        return state

    def _has_active_fences(self, chat_id: str) -> bool:
        return any(
            fence.chat_id == chat_id and not fence.done_event.is_set()
            for fence in self._fences.values()
        )

    def _evict_excess_chats(self) -> None:
        if len(self._chats) <= self._max_tracked_chats:
            return
        for cid in list(self._chats.keys()):
            if len(self._chats) <= self._max_tracked_chats:
                break
            state = self._chats[cid]
            if not state.lock.locked() and not self._has_active_fences(cid):
                self._chats.pop(cid, None)
                for tid in [tid for tid, f in self._fences.items() if f.chat_id == cid]:
                    self._fences.pop(tid, None)

    def register_task(self, chat_id: str, task_id: str, initial_revision: int = 1) -> int:
        """Initialize revision fence state for a new task."""
        self._fences[task_id] = _TaskFenceState(
            chat_id=chat_id,
            latest_revision=initial_revision,
        )
        return initial_revision

    def bump_revision(self, task_id: str) -> int:
        """Atomically increment the task's monotonic revision (invalidating prior drafts)."""
        fence = self._fences.get(task_id)
        if fence is None:
            raise KeyError(f"Unknown task fence: {task_id}")
        fence.latest_revision += 1
        fence.done_event.clear()
        return fence.latest_revision

    def reopen_task(self, task_id: str) -> int:
        """Re-open a completed warm task for an extension turn at revision + 1."""
        fence = self._fences.get(task_id)
        if fence is None:
            raise KeyError(f"Unknown task fence: {task_id}")
        if fence.cancelled:
            raise RuntimeError(f"Cannot reopen cancelled task {task_id}")
        fence.latest_revision += 1
        fence.done_event.clear()
        return fence.latest_revision

    def latest_revision(self, task_id: str) -> int | None:
        """Return current latest revision for a task, or None if unknown/evicted."""
        fence = self._fences.get(task_id)
        return fence.latest_revision if fence is not None else None

    def mark_cancelled(self, task_id: str) -> None:
        """Mark task cancelled and unblock any downstream dependent tasks."""
        fence = self._fences.get(task_id)
        if fence is not None:
            fence.cancelled = True
            fence.done_event.set()

    def mark_done(self, task_id: str) -> None:
        """Signal that task reached a resting/completed state for causal barriers."""
        fence = self._fences.get(task_id)
        if fence is not None:
            fence.done_event.set()

    def evict_task(self, task_id: str) -> None:
        """Remove a settled task fence to bound long-running memory usage."""
        fence = self._fences.get(task_id)
        if fence is not None and fence.done_event.is_set():
            self._fences.pop(task_id, None)

    def evict_chat(self, chat_id: str) -> None:
        """Reclaim outbound state for an idle chat when no active fences remain."""
        state = self._chats.get(chat_id)
        if state is not None and not state.lock.locked() and not self._has_active_fences(chat_id):
            self._chats.pop(chat_id, None)

    async def clear_chat(self, chat_id: str) -> int:
        """Force-clear all fences and outbound state for a single chat."""
        removed_fences = 0
        for tid, fence in list(self._fences.items()):
            if fence.chat_id == chat_id:
                fence.cancelled = True
                fence.done_event.set()
                self._fences.pop(tid, None)
                removed_fences += 1

        state = self._chats.get(chat_id)
        if state is not None:
            async with state.lock:
                self._chats.pop(chat_id, None)
        return removed_fences

    def get_outbound(self, chat_id: str) -> list[OutboundMessage]:
        """Return ordered outbound messages committed for a chat without mutating state."""
        state = self._chats.get(chat_id)
        return list(state.outbound) if state is not None else []

    def _run_on_commit(self, committed: OutboundMessage) -> None:
        if self._on_commit is None:
            return
        try:
            self._on_commit(committed)
        except Exception as exc:  # noqa: BLE001 - post-commit callback must not fail committed message
            logger.exception("Egress on_commit callback failed for task %s", committed.task_id)
            self._events.emit(
                "egress_on_commit_failed",
                committed.chat_id,
                task_id=committed.task_id,
                revision=committed.revision,
                payload={"error": str(exc), "error_type": type(exc).__name__},
            )

    async def wait_for_dependencies(
        self,
        task_id: str,
        depends_on: list[str] | None,
        *,
        timeout_seconds: float | None = None,
    ) -> None:
        """Await causal barriers for any non-self dependencies without holding semaphores."""
        timeout = self._dependency_timeout if timeout_seconds is None else timeout_seconds
        task_fence = self._fences.get(task_id)
        chat_id = task_fence.chat_id if task_fence is not None else "unknown"

        for dep_id in depends_on or []:
            if dep_id == task_id:
                continue
            dep_fence = self._fences.get(dep_id)
            if dep_fence is None:
                self._events.emit(
                    "egress_unknown_dependency",
                    chat_id,
                    task_id=task_id,
                    payload={"dependency_task_id": dep_id},
                )
                continue
            try:
                await asyncio.wait_for(dep_fence.done_event.wait(), timeout=timeout)
            except TimeoutError:
                self._events.emit(
                    "egress_dependency_timeout",
                    chat_id,
                    task_id=task_id,
                    payload={
                        "dependency_task_id": dep_id,
                        "timeout_seconds": timeout,
                    },
                )

    async def try_commit(
        self,
        task_id: str,
        expected_revision: int,
        message: OutboundMessage,
        depends_on: list[str] | None = None,
    ) -> CommitResult:
        """Commit an outbound message if revision fence passes after causal barriers."""
        await self.wait_for_dependencies(task_id, depends_on)

        fence = self._fences.get(task_id)
        if fence is None:
            return CommitResult(accepted=False, reason="unknown_task", latest_revision=0)

        if message.chat_id != fence.chat_id:
            raise ValueError(
                f"Chat mismatch for task {task_id}: message chat_id={message.chat_id!r} "
                f"!= fence chat_id={fence.chat_id!r}"
            )

        chat_state = self._get_or_create_chat(message.chat_id)
        async with chat_state.lock:
            if fence.cancelled:
                self._events.emit(
                    "egress_fenced_cancelled",
                    message.chat_id,
                    task_id=task_id,
                    revision=expected_revision,
                )
                return CommitResult(
                    accepted=False,
                    reason="cancelled",
                    latest_revision=fence.latest_revision,
                )

            if expected_revision <= fence.committed_revision:
                self._events.emit(
                    "egress_fenced_duplicate",
                    message.chat_id,
                    task_id=task_id,
                    revision=expected_revision,
                    payload={"committed_revision": fence.committed_revision},
                )
                return CommitResult(
                    accepted=False,
                    reason="already_committed",
                    latest_revision=fence.latest_revision,
                )

            if expected_revision != fence.latest_revision:
                self._events.emit(
                    "egress_fenced_stale",
                    message.chat_id,
                    task_id=task_id,
                    revision=expected_revision,
                    payload={"latest_revision": fence.latest_revision},
                )
                return CommitResult(
                    accepted=False,
                    reason="stale_revision",
                    latest_revision=fence.latest_revision,
                )

            chat_state.seq += 1
            committed = message.model_copy(
                update={
                    "chat_seq": chat_state.seq,
                    "revision": expected_revision,
                }
            )
            chat_state.outbound.append(committed)
            fence.committed_revision = expected_revision
            fence.done_event.set()
            self._run_on_commit(committed)

        self._events.emit(
            "egress_committed",
            committed.chat_id,
            task_id=task_id,
            revision=expected_revision,
            payload={
                "chat_seq": committed.chat_seq,
                "reply_to_message_id": committed.reply_to_message_id,
                "target_sender_name": committed.target_sender_name,
                "text_preview": committed.text[:140],
            },
        )
        return CommitResult(
            accepted=True,
            reason="committed",
            chat_seq=committed.chat_seq,
            latest_revision=fence.latest_revision,
        )

    async def commit_direct(self, message: OutboundMessage) -> OutboundMessage:
        """Commit an immediate router direct reply without a worker fence.

        Direct replies intentionally bypass revision fencing and causal barriers
        and are reserved for stateless meta-acknowledgements or routing fallbacks.
        """
        chat_state = self._get_or_create_chat(message.chat_id)
        async with chat_state.lock:
            chat_state.seq += 1
            committed = message.model_copy(update={"chat_seq": chat_state.seq})
            chat_state.outbound.append(committed)
            self._run_on_commit(committed)

        self._events.emit(
            "egress_committed",
            committed.chat_id,
            task_id=committed.task_id,
            revision=committed.revision,
            payload={
                "chat_seq": committed.chat_seq,
                "reply_to_message_id": committed.reply_to_message_id,
                "target_sender_name": committed.target_sender_name,
                "text_preview": committed.text[:140],
                "direct": True,
            },
        )
        return committed
