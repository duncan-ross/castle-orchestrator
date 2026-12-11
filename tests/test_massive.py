"""Deterministic unit tests for MassiveMarketDataClient auth, retries, and edge cases."""

import httpx
import pytest

from castle_orchestrator.events import EventBus
from castle_orchestrator.providers.massive import MassiveMarketDataClient
from castle_orchestrator.tools.market_tools import ToolRegistry
from castle_orchestrator.tools.single_flight import SingleFlightCache


async def test_bearer_header_auth_and_sanitized_errors_never_leak_api_key() -> None:
    secret = "super_secret_massive_key_12345"
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(404, json={"error": "Not found"})

    client = MassiveMarketDataClient(
        api_key=secret,
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    try:
        with pytest.raises(RuntimeError) as exc_info:
            await client.get_live_quote("NVDA")

        assert len(seen_requests) == 1
        req = seen_requests[0]
        assert req.headers.get("Authorization") == f"Bearer {secret}"
        assert "apiKey" not in str(req.url)
        assert secret not in str(exc_info.value)
        assert "HTTP 404" in str(exc_info.value)
    finally:
        await client.close()


async def test_retries_transient_5xx_and_transport_errors_and_fails_fast_on_long_retry_after() -> None:
    secret = "secret_key_retry"
    attempts = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("Connection reset", request=request)
        if attempts == 2:
            return httpx.Response(503, json={"error": "Service unavailable"})
        return httpx.Response(
            200,
            json={
                "ticker": {
                    "ticker": "NVDA",
                    "todaysChange": 1.72,
                    "todaysChangePerc": 1.15,
                    "updated": 1,
                    "lastTrade": {"p": 151.72},
                    "lastQuote": {"p": 151.70, "P": 151.74},
                    "day": {"o": 150.0, "h": 152.0, "l": 149.0, "c": 151.72, "vw": 151.1, "v": 1000},
                    "prevDay": {"c": 150.0},
                }
            },
        )

    client = MassiveMarketDataClient(
        api_key=secret,
        transport=httpx.MockTransport(flaky_handler),
        max_retries=2,
        max_retry_sleep_seconds=0.05,
    )
    try:
        res = await client.get_live_quote("NVDA")
        assert attempts == 3
        assert res["price"] == 151.72
        assert res["prev_close"] == 150.0
    finally:
        await client.close()

    # Long Retry-After (60s > 5s cap) fails fast in 1 attempt instead of retrying early.
    rl_attempts = 0

    def rate_limit_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal rl_attempts
        rl_attempts += 1
        return httpx.Response(429, headers={"Retry-After": "60"}, json={"error": "Rate limited"})

    rl_client = MassiveMarketDataClient(
        api_key=secret,
        transport=httpx.MockTransport(rate_limit_handler),
        max_retries=2,
        max_retry_sleep_seconds=5.0,
    )
    try:
        with pytest.raises(RuntimeError, match="Retry-After=60.0s"):
            await rl_client.get_live_quote("NVDA")
        assert rl_attempts == 1
    finally:
        await rl_client.close()


async def test_empty_live_quote_raises_lookup_error_and_is_not_cached() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"ticker": {}})
        return httpx.Response(
            200,
            json={
                "ticker": {
                    "ticker": "NVDA",
                    "lastTrade": {"p": 100.5},
                    "day": {"o": 100.0, "h": 101.0, "l": 99.0, "vw": 100.2, "v": 500},
                    "prevDay": {"c": 100.0},
                }
            },
        )

    client = MassiveMarketDataClient(
        api_key="test_key",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    events = EventBus()
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    tools = ToolRegistry(client, cache, events)

    try:
        first = await tools.execute(
            "get_live_quote",
            {"ticker": "NVDA"},
            chat_id="c1",
            requester_task_id="t1",
            revision=1,
        )
        assert "error" in first
        assert "No live quote snapshot" in first["error"]

        # Because empty data raised LookupError, the error was NOT cached.
        second = await tools.execute(
            "get_live_quote",
            {"ticker": "NVDA"},
            chat_id="c1",
            requester_task_id="t2",
            revision=1,
        )
        assert second["price"] == 100.5
        assert calls == 2
        assert [e.event_type for e in events.history("c1") if e.event_type in {"tool_call_failed", "tool_call_completed"}] == [
            "tool_call_failed",
            "tool_call_completed",
        ]
    finally:
        await client.close()


async def test_daily_bars_handles_missing_hl_and_computes_exact_return_intervals() -> None:
    # 31 bars for days=30 should yield return_intervals=30, even when h/l are omitted.
    bars = [{"c": 100.0 + i} for i in range(35)]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": bars})

    client = MassiveMarketDataClient(
        api_key="test_key",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    try:
        res = await client.get_daily_bars("NVDA", days=30)
        assert res["bars_count"] == 31
        assert res["return_intervals"] == 30
        assert res["period_high"] is None
        assert res["period_low"] is None
        assert res["first_close"] == 104.0
        assert res["last_close"] == 134.0
    finally:
        await client.close()


async def test_overnight_zeroed_snapshot_falls_back_to_prev_day_session() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ticker": {
                    "ticker": "AAPL",
                    "todaysChange": 0,
                    "todaysChangePerc": 0,
                    "updated": 0,
                    "day": {"o": 0, "h": 0, "l": 0, "c": 0, "v": 0, "vw": 0},
                    "lastQuote": {"P": 0, "S": 0, "p": 0, "s": 0, "t": 0},
                    "lastTrade": {"p": 0, "s": 0, "t": 0},
                    "prevDay": {
                        "o": 348.2,
                        "h": 351.78,
                        "l": 340.87,
                        "c": 341.43,
                        "v": 40_289_048,
                        "vw": 343.82,
                    },
                }
            },
        )

    client = MassiveMarketDataClient(
        api_key="test_key",
        transport=httpx.MockTransport(handler),
        max_retries=0,
    )
    try:
        res = await client.get_live_quote("AAPL")
        assert res["market_session"] == "closed_last_session"
        assert res["price"] == 341.43
        assert res["day_open"] == 348.2
        assert res["bid"] is None
        assert res["ask"] is None
    finally:
        await client.close()
