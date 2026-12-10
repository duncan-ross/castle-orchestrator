"""Deterministic tests for SingleFlightCache coalescing, shielding, TTL, and errors."""

import asyncio
from contextlib import suppress

import pytest

from castle_orchestrator.tools.single_flight import SingleFlightCache


async def test_concurrent_coalescing_hits_upstream_once() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    calls = 0

    async def fetcher() -> dict[str, str]:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        return {"ticker": "NVDA", "close": "151.72"}

    results = await asyncio.gather(*[cache.get_or_fetch("prev:NVDA", fetcher) for _ in range(5)])

    assert calls == 1
    sources = [src for _, src in results]
    assert sources.count("upstream") == 1
    assert sources.count("coalesced") == 4
    assert cache.stats.upstream_calls == 1
    assert cache.stats.coalesced_hits == 4


async def test_shield_protects_other_waiters_when_initiator_cancels() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    started = asyncio.Event()
    release = asyncio.Event()

    async def fetcher() -> str:
        started.set()
        await release.wait()
        return "NVDA_OK"

    initiator = asyncio.create_task(cache.get_or_fetch("k:NVDA", fetcher))
    await started.wait()
    waiter = asyncio.create_task(cache.get_or_fetch("k:NVDA", fetcher))
    await asyncio.sleep(0)

    initiator.cancel()
    with suppress(asyncio.CancelledError):
        await initiator

    release.set()
    value, source = await waiter
    assert value == "NVDA_OK"
    assert source == "coalesced"


async def test_ttl_cache_hit_and_expiry() -> None:
    cache = SingleFlightCache(default_ttl_seconds=0.05)
    calls = 0

    async def fetcher() -> int:
        nonlocal calls
        calls += 1
        return calls

    v1, s1 = await cache.get_or_fetch("k:AAPL", fetcher)
    v2, s2 = await cache.get_or_fetch("k:AAPL", fetcher)
    assert (v1, s1) == (1, "upstream")
    assert (v2, s2) == (1, "cache")

    await asyncio.sleep(0.06)
    v3, s3 = await cache.get_or_fetch("k:AAPL", fetcher)
    assert (v3, s3) == (2, "upstream")


async def test_upstream_error_propagates_and_allows_retry() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    attempt = 0

    async def flaky_fetcher() -> str:
        nonlocal attempt
        attempt += 1
        await asyncio.sleep(0.02)
        if attempt == 1:
            raise RuntimeError("Upstream 503")
        return "RECOVERED"

    t1 = asyncio.create_task(cache.get_or_fetch("k:TSLA", flaky_fetcher))
    t2 = asyncio.create_task(cache.get_or_fetch("k:TSLA", flaky_fetcher))

    r1, r2 = await asyncio.gather(t1, t2, return_exceptions=True)
    assert isinstance(r1, RuntimeError)
    assert isinstance(r2, RuntimeError)

    val, src = await cache.get_or_fetch("k:TSLA", flaky_fetcher)
    assert val == "RECOVERED"
    assert src == "upstream"
    assert attempt == 2


async def test_lru_bounds_cache_entries() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0, max_entries=2)
    calls: list[str] = []

    async def make_fetch(k: str) -> dict[str, str]:
        calls.append(k)
        return {"k": k}

    await cache.get_or_fetch("k1", lambda: make_fetch("k1"))
    await cache.get_or_fetch("k2", lambda: make_fetch("k2"))
    # Touch k1 so k2 becomes LRU.
    await cache.get_or_fetch("k1", lambda: make_fetch("k1"))
    await cache.get_or_fetch("k3", lambda: make_fetch("k3"))

    assert list(cache._cache.keys()) == ["k1", "k3"]
    # k2 was evicted so fetching it hits upstream again.
    _, src = await cache.get_or_fetch("k2", lambda: make_fetch("k2"))
    assert src == "upstream"


async def test_returned_values_are_defensively_copied_and_clear_blocks_stale_populate() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_fetch() -> dict[str, list[int]]:
        started.set()
        await release.wait()
        return {"nums": [1, 2]}

    t1 = asyncio.create_task(cache.get_or_fetch("k:mut", slow_fetch))
    await asyncio.wait_for(started.wait(), timeout=1.0)

    # Clear cache while slow_fetch is in flight; slow_fetch must NOT repopulate cache.
    cache.clear()
    release.set()
    v1, s1 = await t1
    assert s1 == "upstream"
    v1["nums"].append(999)

    # Cache must still be empty after clear() -> next fetch hits upstream cleanly.
    v2, s2 = await cache.get_or_fetch("k:mut", lambda: asyncio.sleep(0, result={"nums": [3]}))
    assert s2 == "upstream"
    assert v2 == {"nums": [3]}

    # Cached copy must not reflect caller mutation.
    v2["nums"].append(888)
    v3, s3 = await cache.get_or_fetch("k:mut", lambda: asyncio.sleep(0, result={"nums": [4]}))
    assert s3 == "cache"
    assert v3 == {"nums": [3]}


async def test_negative_cache_ttl_avoids_retry_storm_and_clones_exception_traceback() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0, negative_ttl_seconds=0.1)
    attempts = 0

    async def failing_fetcher() -> str:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0.01)
        raise RuntimeError("Downstream 429")

    r1, r2 = await asyncio.gather(
        cache.get_or_fetch("k:neg", failing_fetcher),
        cache.get_or_fetch("k:neg", failing_fetcher),
        return_exceptions=True,
    )
    assert isinstance(r1, RuntimeError) and isinstance(r2, RuntimeError)
    assert r1 is not r2
    assert attempts == 1

    # Immediate retry within negative TTL hits negative cache without calling upstream.
    with pytest.raises(RuntimeError, match="Downstream 429"):
        await cache.get_or_fetch("k:neg", failing_fetcher)
    assert attempts == 1
    assert cache.stats.negative_cache_hits == 1


async def test_shutdown_cancels_in_flight_fetch_tasks_without_turning_cancel_into_error() -> None:
    cache = SingleFlightCache(default_ttl_seconds=60.0)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def hanging_fetcher() -> str:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    waiter = asyncio.create_task(cache.get_or_fetch("k:hang", hanging_fetcher))
    await asyncio.wait_for(started.wait(), timeout=1.0)

    await cache.shutdown()
    await asyncio.wait_for(cancelled.wait(), timeout=1.0)
    with suppress(asyncio.CancelledError):
        await waiter
    assert cache.stats.errors == 0
    assert cache._in_flight == {}
