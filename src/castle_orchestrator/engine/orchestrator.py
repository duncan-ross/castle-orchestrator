"""Top-level ChatOrchestrator managing debouncing, concurrency limits, and task lifecycle."""

from __future__ import annotations

import asyncio
import re
from collections import defaultdict
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from castle_orchestrator.analytics import AnalyticsTracker
from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.egress import EgressSequencer
from castle_orchestrator.engine.peer_directory import PeerContextDirectory
from castle_orchestrator.engine.router import IngressRouter
from castle_orchestrator.engine.worker import TaskWorker
from castle_orchestrator.events import EventBus
from castle_orchestrator.models import (
    Amendment,
    AmendmentKind,
    ChatMessage,
    OutboundMessage,
    RouterAction,
    RouterActionType,
    TaskHandle,
    TaskStatus,
    new_id,
    utc_now,
)
from castle_orchestrator.providers.base import LLMClient, MarketDataClient
from castle_orchestrator.tools.market_tools import ToolRegistry
from castle_orchestrator.tools.single_flight import SingleFlightCache

_ACTIVE_STATUSES: set[TaskStatus] = {
    TaskStatus.QUEUED,
    TaskStatus.RUNNING,
    TaskStatus.AMENDING,
    TaskStatus.DRAFTING,
}
_EXTENDABLE_STATUSES: set[TaskStatus] = _ACTIVE_STATUSES | {TaskStatus.COMPLETED}
_DEAD_STATUSES: set[TaskStatus] = {TaskStatus.CANCELLED, TaskStatus.FAILED}


@dataclass
class _DebounceBuffer:
    messages: list[ChatMessage] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None


def compile_bot_mention_pattern(bot_mention: str) -> re.Pattern[str] | None:
    """Compile a case-insensitive token-boundary pattern for the configured bot wake-word."""
    mention = bot_mention.strip()
    if not mention:
        return None
    return re.compile(rf"(?<!\w){re.escape(mention)}(?!\w)", re.IGNORECASE)


class ChatOrchestrator:
    """Coordinates concurrent agent execution across one or more busy group chats."""

    def __init__(
        self,
        *,
        llm_client: LLMClient,
        market_client: MarketDataClient,
        settings: OrchestratorSettings | None = None,
    ) -> None:
        self.settings = settings or OrchestratorSettings()
        self._mention_re = compile_bot_mention_pattern(self.settings.bot_mention)
        self.analytics = AnalyticsTracker()
        self.events = EventBus(
            max_tracked_chats=self.settings.max_tracked_chats,
            on_emit=self.analytics.record_event,
        )
        self.cache = SingleFlightCache(
            default_ttl_seconds=self.settings.tool_cache_ttl_seconds,
            max_entries=self.settings.tool_cache_max_entries,
            negative_ttl_seconds=self.settings.tool_error_cache_ttl_seconds,
        )
        self.peers = PeerContextDirectory(
            self.events,
            warm_ttl_seconds=self.settings.warm_worker_ttl_seconds,
        )
        self.tools = ToolRegistry(
            market_client=market_client,
            cache=self.cache,
            event_bus=self.events,
            peer_directory=self.peers,
            tool_timeout_seconds=self.settings.tool_timeout_seconds,
            max_market_concurrency=self.settings.max_market_concurrency,
        )
        self.router = IngressRouter(
            llm_client=llm_client,
            history_window=self.settings.router_history_window,
            event_bus=self.events,
            timeout_seconds=self.settings.router_timeout_seconds,
            max_tracked_chats=self.settings.max_tracked_chats,
        )
        self.egress = EgressSequencer(
            self.events,
            on_commit=self.router.record_outbound,
            dependency_timeout_seconds=self.settings.dependency_timeout_seconds,
            max_outbound_per_chat=self.settings.max_outbound_per_chat,
            max_tracked_chats=self.settings.max_tracked_chats,
        )
        self._llm = llm_client

        self._global_sem = asyncio.Semaphore(self.settings.max_global_concurrency)
        self._chat_sems: dict[str, asyncio.Semaphore] = defaultdict(
            lambda: asyncio.Semaphore(self.settings.max_chat_concurrency)
        )
        self._chat_route_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._workers: dict[str, TaskWorker] = {}
        self._chat_workers: dict[str, list[str]] = defaultdict(list)
        self._active_tasks: set[asyncio.Task[None]] = set()
        self._debounce_buffers: dict[tuple[str, str], _DebounceBuffer] = {}

    def _has_bot_mention(self, text: str) -> bool:
        """Return True if text contains the configured @castle wake-word on token boundaries."""
        if self._mention_re is None:
            return True
        return bool(self._mention_re.search(text))

    def _record_and_passes_mention_gate(self, message: ChatMessage) -> bool:
        """Record inbound message immediately and enforce deterministic @castle gate if enabled."""
        self.events.emit(
            "message_received",
            message.chat_id,
            payload={
                "message_id": message.id,
                "sender_id": message.sender_id,
                "sender_name": message.sender_name,
                "text": message.text,
            },
        )
        # Record raw inbound message immediately in arrival order so ambient chat stays in context.
        self.router.record_message(message)

        if not self.settings.require_mention:
            return True
        if self._has_bot_mention(message.text):
            return True

        open_buf = self._debounce_buffers.get((message.chat_id, message.sender_id))
        if open_buf is not None and open_buf.messages:
            return True

        self.events.emit(
            "mention_gate_skipped",
            message.chat_id,
            payload={
                "message_id": message.id,
                "sender_id": message.sender_id,
                "reason": "missing_mention",
            },
        )
        return False

    async def ingest_message(self, message: ChatMessage) -> None:
        """Accept an inbound group-chat message, applying mention gate and per-sender debounce."""
        if not self._record_and_passes_mention_gate(message):
            return

        if self.settings.debounce_ms <= 0:
            await self._process_message(message, source_message_ids=[message.id])
            return

        self._schedule_debounced_message(message)

    def ingest_message_background(self, message: ChatMessage) -> None:
        """Accept an inbound message without blocking HTTP callers on routing LLM latency."""
        if not self._record_and_passes_mention_gate(message):
            return

        if self.settings.debounce_ms <= 0:
            task = asyncio.create_task(
                self._safe_process_message(message, source_message_ids=[message.id])
            )
            self._track_task(task)
            return

        self._schedule_debounced_message(message)

    async def _safe_process_message(
        self,
        message: ChatMessage,
        *,
        source_message_ids: list[str],
    ) -> None:
        try:
            await self._process_message(message, source_message_ids=source_message_ids)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - prevent silent unretrieved task exceptions
            self.events.emit(
                "router_failed",
                message.chat_id,
                payload={
                    "message_id": message.id,
                    "sender_id": message.sender_id,
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                },
            )

    def _schedule_debounced_message(self, message: ChatMessage) -> None:

        key = (message.chat_id, message.sender_id)
        buf = self._debounce_buffers.setdefault(key, _DebounceBuffer())
        buf.messages.append(message)
        if buf.timer_task is not None and not buf.timer_task.done():
            buf.timer_task.cancel()

        async def _flush_after_delay() -> None:
            try:
                await asyncio.sleep(self.settings.debounce_ms / 1000.0)
            except asyncio.CancelledError:
                return
            current = self._debounce_buffers.pop(key, None)
            if current is None or not current.messages:
                return
            if len(current.messages) == 1:
                coalesced = current.messages[0]
            else:
                first = current.messages[0]
                last = current.messages[-1]
                coalesced = ChatMessage(
                    id=last.id,
                    chat_id=first.chat_id,
                    sender_id=first.sender_id,
                    sender_name=first.sender_name,
                    text="\n".join(m.text for m in current.messages),
                    timestamp=last.timestamp,
                    reply_to_message_id=first.reply_to_message_id,
                )
                self.events.emit(
                    "debounce_coalesced",
                    coalesced.chat_id,
                    payload={
                        "sender_id": coalesced.sender_id,
                        "merged_count": len(current.messages),
                        "merged_message_ids": [m.id for m in current.messages],
                    },
                )
            await self._safe_process_message(
                coalesced,
                source_message_ids=[m.id for m in current.messages],
            )

        buf.timer_task = asyncio.create_task(_flush_after_delay())
        self._track_task(buf.timer_task)

    async def _process_message(
        self,
        message: ChatMessage,
        *,
        source_message_ids: list[str] | None = None,
    ) -> None:
        # Serialize only control-plane routing per chat so rapid flushes see
        # linearizable TaskHandles; worker execution remains concurrent.
        msg_ids = source_message_ids or [message.id]
        async with self._chat_route_locks[message.chat_id]:
            handles = self.get_task_handles(message.chat_id)
            decision = await self.router.route(
                message,
                handles,
                exclude_message_ids=set(msg_ids),
            )
            self.events.emit(
                "router_decision",
                message.chat_id,
                payload={
                    "message_id": message.id,
                    "reasoning": decision.reasoning,
                    "actions": [a.model_dump() for a in decision.actions],
                    "used_fallback": decision.used_fallback,
                    "token_usage": decision.token_usage,
                },
            )
            if decision.skipped_invalid_actions:
                self.events.emit(
                    "router_action_validation_skipped",
                    message.chat_id,
                    payload={
                        "message_id": message.id,
                        "skipped_count": len(decision.skipped_invalid_actions),
                        "skipped": decision.skipped_invalid_actions,
                    },
                )
            if decision.used_fallback:
                self.events.emit(
                    "router_fallback_used",
                    message.chat_id,
                    payload={"message_id": message.id, "reasoning": decision.reasoning},
                )

            for action in decision.actions:
                await self._dispatch_action(message, action, source_message_ids=msg_ids)

    async def _dispatch_action(
        self,
        message: ChatMessage,
        action: RouterAction,
        *,
        source_message_ids: list[str] | None = None,
    ) -> None:
        msg_ids = source_message_ids or [message.id]
        if action.action == RouterActionType.IGNORE:
            self.events.emit(
                "router_ignored",
                message.chat_id,
                payload={"message_id": message.id, "reason": action.reason},
            )
            return

        if action.action == RouterActionType.DIRECT_REPLY:
            reply_text = action.direct_reply_text or action.prompt or "Got it."
            await self.egress.commit_direct(
                OutboundMessage(
                    chat_id=message.chat_id,
                    task_id=new_id("direct"),
                    revision=1,
                    reply_to_message_id=message.id,
                    target_sender_name=message.sender_name,
                    text=reply_text,
                )
            )
            return

        if action.action == RouterActionType.NEW_TASK:
            self._spawn_worker(message, action, related_message_ids=msg_ids)
            return

        if action.action == RouterActionType.AMEND_TASK:
            target = self._resolve_target_worker(
                message.chat_id,
                action.target_task_id,
                message.sender_id,
                fallback_statuses=_ACTIVE_STATUSES,
            )
            if target is None:
                target = self._resolve_target_worker(
                    message.chat_id,
                    action.target_task_id,
                    message.sender_id,
                    fallback_statuses={TaskStatus.COMPLETED},
                )

            if target is None or target.handle.status in _DEAD_STATUSES:
                self.events.emit(
                    "amend_fallback_new_task",
                    message.chat_id,
                    task_id=target.handle.task_id if target else action.target_task_id,
                    payload={
                        "message_id": message.id,
                        "reason": target.handle.status.value if target else "not_found",
                    },
                )
                self._spawn_worker(message, action, related_message_ids=msg_ids)
                return

            if target.handle.status == TaskStatus.COMPLETED:
                # Completed milliseconds before amendment arrived -> wake warm worker cleanly.
                self._extend_worker(target, message, action, related_message_ids=msg_ids)
                return

            amend_kind = action.amendment_kind or AmendmentKind.ADDITIVE
            if (
                amend_kind == AmendmentKind.PIVOT
                and target.handle.owner_id != message.sender_id
            ):
                self.events.emit(
                    "pivot_rejected_not_owner",
                    message.chat_id,
                    task_id=target.handle.task_id,
                    payload={
                        "message_id": message.id,
                        "owner_id": target.handle.owner_id,
                        "requester_id": message.sender_id,
                    },
                )
                self._spawn_worker(message, action, related_message_ids=msg_ids)
                return

            new_rev = self.egress.bump_revision(target.handle.task_id)
            for mid in msg_ids:
                if mid not in target.handle.related_message_ids:
                    target.handle.related_message_ids.append(mid)
            amd = Amendment(
                message_id=message.id,
                sender_id=message.sender_id,
                sender_name=message.sender_name,
                text=action.prompt or message.text,
                kind=amend_kind,
                revision=new_rev,
                tickers=[t.strip().upper() for t in action.tickers if t.strip()],
            )
            target.submit_amendment(amd)
            return

        if action.action == RouterActionType.EXTEND_TASK:
            target = self._resolve_target_worker(
                message.chat_id,
                action.target_task_id,
                message.sender_id,
                fallback_statuses=_EXTENDABLE_STATUSES,
            )
            if target is not None and target.handle.status == TaskStatus.COMPLETED:
                self._extend_worker(target, message, action, related_message_ids=msg_ids)
                return

            valid_deps = [
                dep_id
                for dep_id in action.depends_on
                if (w := self._workers.get(dep_id)) is not None
                and w.handle.chat_id == message.chat_id
                and w.handle.status not in _DEAD_STATUSES
            ]
            if target is not None and target.handle.status in _ACTIVE_STATUSES:
                if target.handle.task_id not in valid_deps:
                    valid_deps.append(target.handle.task_id)
            else:
                self.events.emit(
                    "extend_fallback_new_task",
                    message.chat_id,
                    task_id=target.handle.task_id if target else action.target_task_id,
                    payload={
                        "message_id": message.id,
                        "reason": target.handle.status.value if target else "not_found",
                    },
                )

            patched = action.model_copy(update={"depends_on": valid_deps})
            self._spawn_worker(message, patched, related_message_ids=msg_ids)
            return

        if action.action == RouterActionType.CANCEL_TASK:
            target = self._resolve_target_worker(
                message.chat_id,
                action.target_task_id,
                message.sender_id,
                fallback_statuses=_ACTIVE_STATUSES,
            )
            if target is None:
                self.events.emit(
                    "cancel_noop",
                    message.chat_id,
                    task_id=action.target_task_id,
                    payload={"message_id": message.id, "reason": "not_found"},
                )
                return
            if target.handle.status.is_terminal:
                self.events.emit(
                    "cancel_noop",
                    message.chat_id,
                    task_id=target.handle.task_id,
                    payload={
                        "message_id": message.id,
                        "reason": "already_terminal",
                        "status": target.handle.status.value,
                    },
                )
                return
            if target.handle.owner_id != message.sender_id:
                self.events.emit(
                    "cancel_rejected_not_owner",
                    message.chat_id,
                    task_id=target.handle.task_id,
                    payload={
                        "message_id": message.id,
                        "owner_id": target.handle.owner_id,
                        "requester_id": message.sender_id,
                    },
                )
                return
            target.cancel()
            return

        self.events.emit(
            "router_unknown_action",
            message.chat_id,
            payload={"message_id": message.id, "action": str(action.action)},
        )

    def _resolve_target_worker(
        self,
        chat_id: str,
        target_task_id: str | None,
        sender_id: str,
        *,
        fallback_statuses: set[TaskStatus] | None = None,
    ) -> TaskWorker | None:
        if target_task_id and target_task_id in self._workers:
            worker = self._workers[target_task_id]
            if worker.handle.chat_id == chat_id:
                return worker
        # Fallback: most recent eligible worker owned by this sender in this chat.
        for tid in reversed(self._chat_workers.get(chat_id, [])):
            worker = self._workers.get(tid)
            if worker is None or worker.handle.owner_id != sender_id:
                continue
            if fallback_statuses is not None and worker.handle.status not in fallback_statuses:
                continue
            return worker
        return None

    def _track_task(self, task: asyncio.Task[None]) -> None:
        self._active_tasks.add(task)
        task.add_done_callback(self._active_tasks.discard)

    def _evict_stale_workers(self, chat_id: str) -> int:
        """Evict expired or excess terminal workers for a chat to bound memory."""
        tids = self._chat_workers.get(chat_id)
        if not tids:
            return 0

        now = utc_now()
        ttl = self.settings.warm_worker_ttl_seconds
        to_evict: set[str] = set()

        for tid in tids:
            worker = self._workers.get(tid)
            if worker is None:
                to_evict.add(tid)
                continue
            if worker.handle.status.is_terminal:
                age = (now - worker.handle.updated_at).total_seconds()
                if age > ttl:
                    to_evict.add(tid)

        retained = [tid for tid in tids if tid not in to_evict]
        max_keep = self.settings.max_retained_workers_per_chat
        if len(retained) > max_keep:
            excess = len(retained) - max_keep
            for tid in retained:
                if excess <= 0:
                    break
                worker = self._workers.get(tid)
                if worker is None or worker.handle.status.is_terminal:
                    to_evict.add(tid)
                    excess -= 1

        if not to_evict:
            return 0

        self._chat_workers[chat_id] = [tid for tid in tids if tid not in to_evict]
        for tid in to_evict:
            self._workers.pop(tid, None)
            self.egress.evict_task(tid)
            self.peers.unregister(chat_id, tid)
        return len(to_evict)

    def gc_stale_state(self) -> int:
        """Evict stale terminal workers and clean up idle per-chat state."""
        evicted = 0
        for chat_id in list(self._chat_workers.keys()):
            evicted += self._evict_stale_workers(chat_id)
            has_workers = bool(self._chat_workers.get(chat_id))
            has_debounce = any(cid == chat_id for cid, _ in self._debounce_buffers)
            lock = self._chat_route_locks.get(chat_id)
            if not has_workers and not has_debounce and (lock is None or not lock.locked()):
                self._chat_workers.pop(chat_id, None)
                self._chat_sems.pop(chat_id, None)
                self._chat_route_locks.pop(chat_id, None)
                self.router.evict_chat(chat_id)
                self.egress.evict_chat(chat_id)
                self.peers.evict_chat(chat_id)
                self.events.evict_chat(chat_id)
        evicted += self.peers.gc_all()
        return evicted

    def _spawn_worker(
        self,
        message: ChatMessage,
        action: RouterAction,
        *,
        related_message_ids: list[str] | None = None,
    ) -> TaskWorker:
        task_id = new_id("task")
        tickers = [t.strip().upper() for t in action.tickers if t.strip()]
        linked_ids = list(dict.fromkeys(related_message_ids or [message.id]))
        handle = TaskHandle(
            task_id=task_id,
            chat_id=message.chat_id,
            owner_id=message.sender_id,
            owner_name=message.sender_name,
            origin_message_id=message.id,
            related_message_ids=linked_ids,
            status=TaskStatus.QUEUED,
            revision=1,
            topic=action.topic or message.text[:80],
            tickers=tickers,
            depends_on=list(action.depends_on),
        )
        self.egress.register_task(message.chat_id, task_id, initial_revision=1)
        worker = TaskWorker(
            handle=handle,
            initial_prompt=action.prompt or message.text,
            llm_client=self._llm,
            tool_registry=self.tools,
            egress=self.egress,
            peer_directory=self.peers,
            event_bus=self.events,
            global_semaphore=self._global_sem,
            chat_semaphore=self._chat_sems[message.chat_id],
            max_steps=self.settings.max_worker_steps,
        )
        self._workers[task_id] = worker
        self._chat_workers[message.chat_id].append(task_id)
        async_task = worker.start()
        self._track_task(async_task)
        self._evict_stale_workers(message.chat_id)
        return worker

    def _extend_worker(
        self,
        worker: TaskWorker,
        message: ChatMessage,
        action: RouterAction,
        *,
        related_message_ids: list[str] | None = None,
    ) -> None:
        for mid in related_message_ids or ():
            if mid not in worker.handle.related_message_ids:
                worker.handle.related_message_ids.append(mid)
        async_task = worker.extend(
            message,
            action.prompt or message.text,
            action.tickers,
        )
        self.events.emit(
            "task_extended",
            worker.handle.chat_id,
            task_id=worker.handle.task_id,
            revision=worker.handle.revision,
            payload={
                "owner_name": message.sender_name,
                "tickers": list(worker.handle.tickers),
                "preserved_turns": len(worker.messages),
            },
        )
        self._track_task(async_task)

    async def clear_chat(self, chat_id: str) -> dict[str, int]:
        """Reset all state, workers, outbound, and analytics for a single chat.

        Preserves shared single-flight market cache, all other chats, and monotonic
        WebSocket event sequence numbers for any live subscribers on `chat_id`.
        """
        cleared_debounce = 0
        for key in [k for k in self._debounce_buffers if k[0] == chat_id]:
            buf = self._debounce_buffers.pop(key, None)
            if buf is not None:
                cleared_debounce += 1
                if buf.timer_task is not None and not buf.timer_task.done():
                    buf.timer_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await buf.timer_task

        for tid in list(self._chat_workers.get(chat_id, ())):
            worker = self._workers.get(tid)
            if worker is not None and not worker.handle.status.is_terminal:
                worker.cancel()

        cleared_workers = 0
        lock = self._chat_route_locks[chat_id]
        async with lock:
            tids = self._chat_workers.pop(chat_id, [])
            for tid in tids:
                worker = self._workers.pop(tid, None)
                if worker is None:
                    continue
                cleared_workers += 1
                if not worker.handle.status.is_terminal:
                    worker.cancel()
                task = worker.active_task
                if task is not None and not task.done():
                    task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await task

            self.router.evict_chat(chat_id)
            await self.egress.clear_chat(chat_id)
            self.peers.evict_chat(chat_id)
            self.events.clear_chat_history(chat_id)
            self.analytics.reset_chat(chat_id)
            self._chat_sems.pop(chat_id, None)

        if not lock.locked():
            self._chat_route_locks.pop(chat_id, None)

        return {
            "cleared_workers": cleared_workers,
            "cleared_debounce": cleared_debounce,
        }

    def get_analytics(self, chat_id: str | None = None) -> dict[str, Any]:
        """Return impact analytics, cache savings, concurrency stats, and warm swarm roster."""
        base = self.analytics.to_summary_dict(chat_id=chat_id)

        raw_cache = self.cache.stats.to_dict()
        upstream_calls = int(raw_cache.get("upstream_calls", 0))
        coalesced_hits = int(raw_cache.get("coalesced_hits", 0))
        cache_hits = int(raw_cache.get("cache_hits", 0))
        negative_cache_hits = int(raw_cache.get("negative_cache_hits", 0))
        upstream_calls_saved = coalesced_hits + cache_hits + negative_cache_hits
        total_tool_requests = upstream_calls + upstream_calls_saved
        cache_hit_rate_pct = (
            round((upstream_calls_saved / total_tool_requests) * 100, 1)
            if total_tool_requests > 0
            else 0.0
        )
        cache = {
            **raw_cache,
            "total_tool_requests": total_tool_requests,
            "upstream_calls_saved": upstream_calls_saved,
            "cache_hit_rate_pct": cache_hit_rate_pct,
        }

        matching_workers = [
            w
            for w in self._workers.values()
            if chat_id is None or w.handle.chat_id == chat_id
        ]
        now = utc_now()
        active_workers = 0
        completed_workers = 0
        cancelled_workers = 0
        failed_workers = 0
        intervals: list[tuple[float, float]] = []
        total_work = 0.0

        for w in matching_workers:
            st = w.handle.status
            if st == TaskStatus.COMPLETED:
                completed_workers += 1
            elif st == TaskStatus.CANCELLED:
                cancelled_workers += 1
            elif st == TaskStatus.FAILED:
                failed_workers += 1
            else:
                active_workers += 1

            start_ts = w.handle.created_at.timestamp()
            end_dt = w.handle.updated_at if st.is_terminal else now
            end_ts = max(start_ts, end_dt.timestamp())
            total_work += end_ts - start_ts
            intervals.append((start_ts, end_ts))

        merged_wall = 0.0
        if intervals:
            intervals.sort(key=lambda iv: iv[0])
            merged: list[list[float]] = [[intervals[0][0], intervals[0][1]]]
            for start_ts, end_ts in intervals[1:]:
                if start_ts <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], end_ts)
                else:
                    merged.append([start_ts, end_ts])
            merged_wall = sum(iv[1] - iv[0] for iv in merged)

        wall_saved = max(0.0, total_work - merged_wall)
        wall_time_reduction_pct = (
            round((wall_saved / total_work) * 100, 1) if total_work > 0 else 0.0
        )
        speedup = (
            round(total_work / merged_wall, 2)
            if merged_wall > 0
            else (1.0 if matching_workers else 0.0)
        )
        concurrency = {
            "active_workers": active_workers,
            "completed_workers": completed_workers,
            "cancelled_workers": cancelled_workers,
            "failed_workers": failed_workers,
            "total_worker_work_seconds": round(total_work, 2),
            "merged_busy_wall_seconds": round(merged_wall, 2),
            "wall_time_saved_seconds": round(wall_saved, 2),
            "wall_time_reduction_pct": wall_time_reduction_pct,
            "concurrency_speedup": speedup,
        }

        sorted_workers = sorted(
            matching_workers,
            key=lambda w: w.handle.updated_at,
            reverse=True,
        )[:15]
        specialists = [
            {
                "task_id": w.handle.task_id,
                "chat_id": w.handle.chat_id,
                "owner_name": w.handle.owner_name,
                "status": w.handle.status.value,
                "revision": w.handle.revision,
                "tickers": list(w.handle.tickers),
                "topic": w.handle.topic,
                "context_messages": len(w.messages),
                "warm_in_peer_dir": self.peers.get_worker(
                    w.handle.chat_id, w.handle.task_id
                )
                is not None,
                "token_usage": dict(w.handle.token_usage),
                "age_seconds": round(
                    max(0.0, (now - w.handle.updated_at).total_seconds()), 1
                ),
            }
            for w in sorted_workers
        ]

        return {
            "scope": chat_id or "all",
            "tracked_chats": sorted(
                set(self._chat_workers.keys()) | set(self.analytics._by_chat.keys())
            ),
            "cache": cache,
            "concurrency": concurrency,
            "specialists": specialists,
            **base,
        }

    def get_task_handles(self, chat_id: str) -> list[TaskHandle]:
        """Return compact TaskHandles for active and recent tasks in a chat."""
        tids = self._chat_workers.get(chat_id, [])[-20:]
        return [
            self._workers[tid].handle.model_copy(deep=True)
            for tid in tids
            if tid in self._workers
        ]

    def get_chat_outbound(self, chat_id: str) -> list[OutboundMessage]:
        """Return ordered outbound responses committed for a chat."""
        return self.egress.get_outbound(chat_id)

    async def wait_idle(self, timeout: float = 10.0) -> None:
        """Wait until all debounce buffers, flushes, and active worker tasks settle."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            pending_timers = [
                buf.timer_task
                for buf in self._debounce_buffers.values()
                if buf.timer_task is not None and not buf.timer_task.done()
            ]
            running_tasks = [t for t in self._active_tasks if not t.done()]
            if not pending_timers and not running_tasks:
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError("Orchestrator did not become idle before timeout")
            await asyncio.wait(
                set(pending_timers) | set(running_tasks),
                timeout=remaining,
                return_when=asyncio.ALL_COMPLETED,
            )

    async def shutdown(self) -> None:
        """Cancel all pending debounce timers, flushes, and active worker tasks cleanly."""
        for buf in list(self._debounce_buffers.values()):
            if buf.timer_task is not None and not buf.timer_task.done():
                buf.timer_task.cancel()
                with suppress(asyncio.CancelledError):
                    await buf.timer_task
        self._debounce_buffers.clear()

        for worker in self._workers.values():
            if not worker.handle.status.is_terminal:
                worker.cancel()

        for task in list(self._active_tasks):
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._active_tasks.clear()
        await self.cache.shutdown()
