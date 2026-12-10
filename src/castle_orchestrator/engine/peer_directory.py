"""Swarm-style PeerContextDirectory allowing completed warm workers to share findings."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from castle_orchestrator.events import EventBus
from castle_orchestrator.models import TaskHandle, TaskStatus

if TYPE_CHECKING:
    from castle_orchestrator.engine.worker import TaskWorker


class PeerContextDirectory:
    """Indexes warm completed TaskWorkers by chat and ticker without bloating the router."""

    def __init__(self, event_bus: EventBus, warm_ttl_seconds: float = 300.0) -> None:
        self._events = event_bus
        self._warm_ttl = warm_ttl_seconds
        self._workers_by_chat: dict[str, dict[str, tuple[TaskWorker, float]]] = {}

    def register(self, worker: TaskWorker) -> None:
        """Register or refresh a TaskWorker in the chat directory."""
        chat_map = self._workers_by_chat.setdefault(worker.handle.chat_id, {})
        chat_map[worker.handle.task_id] = (worker, time.monotonic())

    def touch(self, chat_id: str, task_id: str) -> None:
        """Refresh TTL timestamp for a warm worker."""
        chat_map = self._workers_by_chat.get(chat_id)
        if chat_map and task_id in chat_map:
            worker, _ = chat_map[task_id]
            chat_map[task_id] = (worker, time.monotonic())

    def unregister(self, chat_id: str, task_id: str) -> None:
        """Explicitly remove a worker when evicted by the orchestrator."""
        chat_map = self._workers_by_chat.get(chat_id)
        if chat_map is not None:
            chat_map.pop(task_id, None)
            if not chat_map:
                self._workers_by_chat.pop(chat_id, None)

    def evict_chat(self, chat_id: str) -> None:
        """Drop all peer entries for an idle reclaimed chat."""
        self._workers_by_chat.pop(chat_id, None)

    def _evict_expired(self, chat_id: str) -> int:
        chat_map = self._workers_by_chat.get(chat_id)
        if not chat_map:
            return 0
        now = time.monotonic()
        expired = [
            tid
            for tid, (worker, updated_at) in chat_map.items()
            if worker.handle.status.is_terminal and (now - updated_at) > self._warm_ttl
        ]
        for tid in expired:
            chat_map.pop(tid, None)
        if not chat_map:
            self._workers_by_chat.pop(chat_id, None)
        return len(expired)

    def gc_all(self) -> int:
        """Evict expired terminal peers across all chats, including quiet chats."""
        removed = 0
        for chat_id in list(self._workers_by_chat.keys()):
            removed += self._evict_expired(chat_id)
        return removed

    def get_worker(self, chat_id: str, task_id: str) -> TaskWorker | None:
        """Retrieve a live or warm TaskWorker if still within TTL."""
        self._evict_expired(chat_id)
        entry = self._workers_by_chat.get(chat_id, {}).get(task_id)
        return entry[0] if entry else None

    def get_completed_peer_revision(self, chat_id: str, peer_task_id: str) -> int | None:
        """Return peer revision only if the peer is COMPLETED (never stale/in-flight)."""
        worker = self.get_worker(chat_id, peer_task_id)
        if worker is None or worker.handle.status != TaskStatus.COMPLETED:
            return None
        return worker.handle.revision

    def find_warm_peers(
        self,
        chat_id: str,
        tickers: list[str],
        exclude_task_id: str | None = None,
    ) -> list[TaskHandle]:
        """Return compact handles for COMPLETED warm peers sharing overlapping tickers."""
        self._evict_expired(chat_id)
        target_tickers = {t.strip().upper() for t in tickers if t.strip()}
        if not target_tickers:
            return []
        matches: list[TaskHandle] = []
        for tid, (worker, _) in self._workers_by_chat.get(chat_id, {}).items():
            if tid == exclude_task_id:
                continue
            if worker.handle.status != TaskStatus.COMPLETED:
                continue
            worker_tickers = {t.strip().upper() for t in worker.handle.tickers}
            if target_tickers & worker_tickers:
                matches.append(worker.handle.model_copy(deep=True))
        return matches

    async def query_peer(
        self,
        chat_id: str,
        peer_task_id: str,
        question: str,
        *,
        requester_task_id: str | None = None,
    ) -> dict[str, Any]:
        """Ask a COMPLETED warm peer worker a question against its isolated context."""
        worker = self.get_worker(chat_id, peer_task_id)
        if worker is None:
            return {"error": f"Peer task {peer_task_id} not found or expired"}
        if worker.handle.status != TaskStatus.COMPLETED:
            return {
                "error": (
                    f"Peer task {peer_task_id} is {worker.handle.status.value}; "
                    "only COMPLETED peers can answer peer queries to avoid stale context"
                )
            }

        peer_rev = worker.handle.revision
        answer = await worker.answer_peer_question(question)
        self._events.emit(
            "peer_context_queried",
            chat_id,
            task_id=peer_task_id,
            revision=peer_rev,
            payload={
                "requester_task_id": requester_task_id,
                "question": question,
                "answer_preview": answer[:160],
            },
        )
        return {
            "peer_task_id": peer_task_id,
            "peer_revision": peer_rev,
            "peer_topic": worker.handle.topic,
            "peer_status": worker.handle.status.value,
            "answer": answer,
        }
