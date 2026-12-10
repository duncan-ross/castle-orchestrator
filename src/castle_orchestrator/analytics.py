"""Per-chat and global impact & swarm analytics aggregation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from typing import Any

from castle_orchestrator.models import TelemetryEvent


@dataclass
class ChatMetrics:
    """Cumulative telemetry counters for a single group chat."""

    # Ingress & routing
    messages_received: int = 0
    mention_gate_skipped: int = 0
    debounce_merges: int = 0
    router_calls: int = 0
    banter_ignored: int = 0
    direct_replies: int = 0
    router_input_tokens: int = 0
    router_output_tokens: int = 0
    router_cache_read_tokens: int = 0
    router_cache_creation_tokens: int = 0

    # Swarm & context reuse
    workers_spawned: int = 0
    additive_amendments: int = 0
    pivot_amendments: int = 0
    warm_extensions: int = 0
    peer_queries_answered: int = 0
    stale_drafts_fenced: int = 0
    cross_user_guards_triggered: int = 0
    outbound_replies: int = 0
    tasks_cancelled: int = 0

    # Worker turns & tokens
    worker_llm_turns: int = 0
    worker_input_tokens: int = 0
    worker_output_tokens: int = 0
    worker_cache_read_tokens: int = 0
    worker_cache_creation_tokens: int = 0


class AnalyticsTracker:
    """Maintains lossless per-chat counters driven synchronously from EventBus.emit."""

    def __init__(self) -> None:
        self._by_chat: dict[str, ChatMetrics] = defaultdict(ChatMetrics)

    def record_event(self, event: TelemetryEvent) -> None:
        """Synchronously update per-chat metrics for a telemetry event."""
        m = self._by_chat[event.chat_id]
        et = event.event_type
        payload = event.payload or {}

        if et == "message_received":
            m.messages_received += 1
        elif et == "mention_gate_skipped":
            m.mention_gate_skipped += 1
        elif et == "debounce_coalesced":
            merged_count = int(payload.get("merged_count", 1) or 1)
            m.debounce_merges += max(0, merged_count - 1)
        elif et == "router_decision":
            m.router_calls += 1
            usage = payload.get("token_usage") or {}
            if isinstance(usage, dict):
                m.router_input_tokens += int(usage.get("input_tokens", 0) or 0)
                m.router_output_tokens += int(usage.get("output_tokens", 0) or 0)
                m.router_cache_read_tokens += int(usage.get("cache_read_input_tokens", 0) or 0)
                m.router_cache_creation_tokens += int(
                    usage.get("cache_creation_input_tokens", 0) or 0
                )
        elif et == "router_ignored":
            m.banter_ignored += 1
        elif et == "egress_committed":
            m.outbound_replies += 1
            if payload.get("direct") is True:
                m.direct_replies += 1
        elif et == "task_started" and event.revision == 1:
            m.workers_spawned += 1
        elif et == "task_cancelled":
            m.tasks_cancelled += 1
        elif et == "task_amendment_applied":
            if payload.get("kind") == "PIVOT":
                m.pivot_amendments += 1
            else:
                m.additive_amendments += 1
        elif et == "task_extended":
            m.warm_extensions += 1
        elif et == "peer_context_queried":
            m.peer_queries_answered += 1
        elif et in {"egress_fenced_stale", "egress_fenced_cancelled"}:
            m.stale_drafts_fenced += 1
        elif et in {"cancel_rejected_not_owner", "pivot_rejected_not_owner"}:
            m.cross_user_guards_triggered += 1
        elif et == "llm_turn_completed":
            m.worker_llm_turns += 1
            m.worker_input_tokens += int(payload.get("input_tokens", 0) or 0)
            m.worker_output_tokens += int(payload.get("output_tokens", 0) or 0)
            m.worker_cache_read_tokens += int(payload.get("cache_read_input_tokens", 0) or 0)
            m.worker_cache_creation_tokens += int(
                payload.get("cache_creation_input_tokens", 0) or 0
            )

    def reset_chat(self, chat_id: str) -> None:
        """Clear analytics metrics only for the specified chat."""
        self._by_chat.pop(chat_id, None)

    def aggregate(self, chat_id: str | None = None) -> ChatMetrics:
        """Return metrics for one chat or summed across all tracked chats."""
        if chat_id is not None:
            existing = self._by_chat.get(chat_id)
            return ChatMetrics(**asdict(existing)) if existing is not None else ChatMetrics()

        total = ChatMetrics()
        metric_fields = [f.name for f in fields(ChatMetrics)]
        for entry in self._by_chat.values():
            for fname in metric_fields:
                setattr(total, fname, getattr(total, fname) + getattr(entry, fname))
        return total

    def to_summary_dict(self, chat_id: str | None = None) -> dict[str, Any]:
        """Build structured LLM-savings, prompt-token, and swarm-context summary."""
        m = self.aggregate(chat_id=chat_id)

        router_calls_saved = m.debounce_merges
        worker_spawns_avoided = m.banter_ignored + m.direct_replies
        cold_restarts_avoided = (
            m.additive_amendments + m.warm_extensions + m.peer_queries_answered
        )
        total_llm_calls_saved = (
            router_calls_saved
            + worker_spawns_avoided * 2
            + cold_restarts_avoided
        )
        router_calls_made = m.router_calls
        worker_calls_made = m.worker_llm_turns
        peer_llm_calls_made = m.peer_queries_answered
        total_llm_calls_made = router_calls_made + worker_calls_made + peer_llm_calls_made
        baseline_llm_calls = total_llm_calls_made + total_llm_calls_saved
        llm_call_savings_pct = (
            round((total_llm_calls_saved / baseline_llm_calls) * 100, 1)
            if baseline_llm_calls > 0
            else 0.0
        )

        total_input = m.router_input_tokens + m.worker_input_tokens
        total_output = m.router_output_tokens + m.worker_output_tokens
        total_cache_read = m.router_cache_read_tokens + m.worker_cache_read_tokens
        total_cache_creation = m.router_cache_creation_tokens + m.worker_cache_creation_tokens
        denom = total_input + total_cache_read + total_cache_creation
        prompt_cache_hit_rate_pct = round((total_cache_read / denom) * 100, 1) if denom > 0 else 0.0

        total_filtered_no_worker = m.banter_ignored + m.direct_replies
        reused_warm_worker = m.additive_amendments + m.pivot_amendments + m.warm_extensions
        cancellations_and_guards = m.tasks_cancelled + m.cross_user_guards_triggered
        filter_rate_pct = (
            round((total_filtered_no_worker / m.router_calls) * 100, 1)
            if m.router_calls > 0
            else 0.0
        )
        msg_shielded_pct = (
            round(
                min(
                    100.0,
                    (
                        (
                            m.mention_gate_skipped
                            + m.debounce_merges
                            + total_filtered_no_worker
                            + reused_warm_worker
                            + cancellations_and_guards
                        )
                        / m.messages_received
                    )
                    * 100,
                ),
                1,
            )
            if m.messages_received > 0
            else 0.0
        )

        return {
            "llm_savings": {
                "router_calls_saved_via_debounce": router_calls_saved,
                "worker_spawns_avoided_via_filter": worker_spawns_avoided,
                "cold_restarts_avoided_via_swarm_context": cold_restarts_avoided,
                "total_estimated_llm_calls_saved": total_llm_calls_saved,
                "router_calls_made": router_calls_made,
                "worker_calls_made": worker_calls_made,
                "peer_llm_calls_made": peer_llm_calls_made,
                "total_llm_calls_made": total_llm_calls_made,
                "baseline_llm_calls": baseline_llm_calls,
                "llm_call_savings_pct": llm_call_savings_pct,
            },
            "funnel": {
                "messages_received": m.messages_received,
                "mention_gate_skipped": m.mention_gate_skipped,
                "absorbed_by_debounce": m.debounce_merges,
                "routed_batches": m.router_calls,
                "filtered_banter": m.banter_ignored,
                "handled_direct": m.direct_replies,
                "total_filtered_no_worker": total_filtered_no_worker,
                "escalated_to_new_worker": m.workers_spawned,
                "reused_warm_worker": reused_warm_worker,
                "cancellations_and_guards": cancellations_and_guards,
                "outbound_replies": m.outbound_replies,
                "tasks_cancelled": m.tasks_cancelled,
                "filter_rate_pct": filter_rate_pct,
                "msg_shielded_pct": msg_shielded_pct,
            },
            "tokens": {
                "router": {
                    "input_tokens": m.router_input_tokens,
                    "output_tokens": m.router_output_tokens,
                    "cache_read_input_tokens": m.router_cache_read_tokens,
                    "cache_creation_input_tokens": m.router_cache_creation_tokens,
                },
                "worker": {
                    "input_tokens": m.worker_input_tokens,
                    "output_tokens": m.worker_output_tokens,
                    "cache_read_input_tokens": m.worker_cache_read_tokens,
                    "cache_creation_input_tokens": m.worker_cache_creation_tokens,
                },
                "total_input_tokens": total_input,
                "total_output_tokens": total_output,
                "total_cache_read_tokens": total_cache_read,
                "total_cache_creation_tokens": total_cache_creation,
                "total_prompt_tokens": denom,
                "prompt_cache_hit_rate_pct": prompt_cache_hit_rate_pct,
            },
            "swarm": {
                "workers_spawned": m.workers_spawned,
                "additive_amendments": m.additive_amendments,
                "pivot_amendments": m.pivot_amendments,
                "warm_extensions": m.warm_extensions,
                "peer_queries_answered": m.peer_queries_answered,
                "stale_drafts_fenced": m.stale_drafts_fenced,
                "cross_user_guards_triggered": m.cross_user_guards_triggered,
                "mention_gate_skipped": m.mention_gate_skipped,
                "banter_ignored": m.banter_ignored,
                "direct_replies": m.direct_replies,
                "debounce_merges": m.debounce_merges,
                "messages_received": m.messages_received,
                "router_calls": m.router_calls,
                "worker_llm_turns": m.worker_llm_turns,
            },
        }
