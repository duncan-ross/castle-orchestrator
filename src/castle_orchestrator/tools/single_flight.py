"""Single-flight request coalescing + bounded LRU TTL cache protected by asyncio.shield."""

from __future__ import annotations

import asyncio
import copy
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any


@dataclass
class SingleFlightStats:
    """Observability counters for single-flight coalescing and cache efficiency."""

    upstream_calls: int = 0
    coalesced_hits: int = 0
    cache_hits: int = 0
    negative_cache_hits: int = 0
    errors: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "upstream_calls": self.upstream_calls,
            "coalesced_hits": self.coalesced_hits,
            "cache_hits": self.cache_hits,
            "negative_cache_hits": self.negative_cache_hits,
            "errors": self.errors,
        }


def _clone_exception(exc: BaseException) -> BaseException:
    """Return a shallow copy with a clean traceback so shared failures don't chain frames."""
    cloned = copy.copy(exc)
    cloned.__traceback__ = None
    return cloned


class SingleFlightCache:
    """Coalesces concurrent identical fetches and caches results with bounded LRU + TTL.

    Waiters await ``asyncio.shield(task)`` over a managed background task whose
    outcome is wrapped in ``(ok, payload)`` so cancelling one caller (e.g., on
    a mid-flight PIVOT amendment) never cancels the upstream fetch for other
    coalesced callers and never leaves an unretrieved task exception.
    """

    def __init__(
        self,
        default_ttl_seconds: float = 60.0,
        *,
        max_entries: int = 512,
        negative_ttl_seconds: float = 0.0,
    ) -> None:
        self._default_ttl = default_ttl_seconds
        self._max_entries = max(1, max_entries)
        self._negative_ttl = max(0.0, negative_ttl_seconds)
        self._cache: OrderedDict[str, tuple[float, Any, bool]] = OrderedDict()
        self._in_flight: dict[str, asyncio.Task[tuple[bool, Any]]] = {}
        self._generation = 0
        self.stats = SingleFlightStats()

    def _put_cache(self, key: str, expires_at: float, payload: Any, *, is_ok: bool) -> None:
        self._cache[key] = (expires_at, payload, is_ok)
        self._cache.move_to_end(key)
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)

    async def get_or_fetch(
        self,
        key: str,
        fetcher: Callable[[], Awaitable[Any]],
        ttl_seconds: float | None = None,
        negative_ttl_seconds: float | None = None,
    ) -> tuple[Any, str]:
        """Return ``(value, source)`` where source is cache, coalesced, or upstream."""
        ttl = self._default_ttl if ttl_seconds is None else ttl_seconds
        neg_ttl = self._negative_ttl if negative_ttl_seconds is None else max(0.0, negative_ttl_seconds)
        now = time.monotonic()

        cached = self._cache.get(key)
        if cached is not None:
            expires_at, payload, is_ok = cached
            if now < expires_at:
                self._cache.move_to_end(key)
                if is_ok:
                    self.stats.cache_hits += 1
                    return copy.deepcopy(payload), "cache"
                self.stats.negative_cache_hits += 1
                raise _clone_exception(payload)
            self._cache.pop(key, None)

        existing = self._in_flight.get(key)
        if existing is not None:
            self.stats.coalesced_hits += 1
            ok, payload = await asyncio.shield(existing)
            if not ok:
                raise _clone_exception(payload)
            return copy.deepcopy(payload), "coalesced"

        self.stats.upstream_calls += 1
        start_gen = self._generation

        async def _run() -> tuple[bool, Any]:
            try:
                value = await fetcher()
                stored = copy.deepcopy(value)
                if ttl > 0 and self._generation == start_gen:
                    self._put_cache(key, time.monotonic() + ttl, stored, is_ok=True)
                return True, value
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - wrap cleanly for all waiters
                self.stats.errors += 1
                if neg_ttl > 0 and self._generation == start_gen:
                    self._put_cache(key, time.monotonic() + neg_ttl, exc, is_ok=False)
                return False, exc
            finally:
                if self._in_flight.get(key) is task:
                    self._in_flight.pop(key, None)

        task: asyncio.Task[tuple[bool, Any]] = asyncio.create_task(_run())
        self._in_flight[key] = task

        ok, payload = await asyncio.shield(task)
        if not ok:
            raise _clone_exception(payload)
        return copy.deepcopy(payload), "upstream"

    def clear(self) -> None:
        """Clear cached entries and bump generation so pre-clear fetches cannot repopulate."""
        self._generation += 1
        self._cache.clear()

    async def shutdown(self) -> None:
        """Cancel and await all tracked in-flight fetch tasks cleanly."""
        tasks = list(self._in_flight.values())
        self._in_flight.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError, Exception):
                await task
