"""Live end-to-end smoke test against real Claude + Massive APIs.

Usage:
    .venv/bin/python scripts/live_smoke.py
"""

from __future__ import annotations

import asyncio
import time

from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.orchestrator import ChatOrchestrator
from castle_orchestrator.models import ChatMessage
from castle_orchestrator.providers.claude import ClaudeLLMClient
from castle_orchestrator.providers.massive import MassiveMarketDataClient


async def main() -> int:
    settings = OrchestratorSettings(debounce_ms=0)
    if not settings.anthropic_api_key or not settings.massive_api_key:
        print("ERROR: ANTHROPIC_API_KEY and MASSIVE_API_KEY must be set in .env")
        return 1

    claude = ClaudeLLMClient(
        api_key=settings.anthropic_api_key,
        router_model=settings.claude_router_model,
        worker_model=settings.claude_worker_model,
        router_timeout_seconds=settings.router_timeout_seconds,
        worker_timeout_seconds=settings.worker_llm_timeout_seconds,
        worker_max_tokens=settings.worker_max_tokens,
        max_retries=settings.llm_max_retries,
    )
    massive = MassiveMarketDataClient(
        api_key=settings.massive_api_key,
        base_url=settings.massive_base_url,
        timeout_seconds=settings.http_timeout_seconds,
    )
    orch = ChatOrchestrator(llm_client=claude, market_client=massive, settings=settings)

    t0 = time.monotonic()
    try:
        # Send slow multi-ticker analysis, un-mentioned banter, and a fast single-ticker ask concurrently.
        await asyncio.gather(
            orch.ingest_message(
                ChatMessage(
                    id="live_1",
                    chat_id="live_smoke",
                    sender_id="u_alice",
                    sender_name="Alice",
                    text="@castle Compare NVDA and AMD 30-day return and annualized realized volatility.",
                )
            ),
            orch.ingest_message(
                ChatMessage(
                    id="live_2",
                    chat_id="live_smoke",
                    sender_id="u_dan",
                    sender_name="Dan",
                    text="gm team",
                )
            ),
            orch.ingest_message(
                ChatMessage(
                    id="live_3",
                    chat_id="live_smoke",
                    sender_id="u_bob",
                    sender_name="Bob",
                    text="@castle What is AAPL trading at right now?",
                )
            ),
        )
        await orch.wait_idle(timeout=45.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        outbound = orch.get_chat_outbound("live_smoke")
        handles = orch.get_task_handles("live_smoke")
        metrics = orch.analytics.aggregate("live_smoke")
        print(f"\n=== Live Smoke Complete in {elapsed_ms:.0f} ms ===")
        print(
            f"Ingress: received={metrics.messages_received}, "
            f"mention_gate_skipped={metrics.mention_gate_skipped}, "
            f"router_calls={metrics.router_calls}"
        )
        print(f"Cache Stats: {orch.cache.stats.to_dict()}")
        print(f"Tasks ({len(handles)}):")
        for h in handles:
            print(f"  - {h.task_id} [{h.status.value}] owner={h.owner_name} tickers={h.tickers} usage={h.token_usage}")

        print(f"\nOutbound Stream ({len(outbound)} messages):")
        for msg in outbound:
            preview = msg.text.replace("\n", " ")[:180]
            print(f"  [seq #{msg.chat_seq} rev={msg.revision} -> @{msg.target_sender_name} reply_to={msg.reply_to_message_id}] {preview}")

        return 0 if len(outbound) == 2 else 1
    finally:
        await orch.shutdown()
        await massive.close()
        await claude.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
