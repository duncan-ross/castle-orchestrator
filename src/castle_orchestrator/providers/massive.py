"""Massive (formerly Polygon.io) REST market data client."""

from __future__ import annotations

import asyncio
import math
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpx

_MARKET_TZ = ZoneInfo("America/New_York")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _normalize_ticker(ticker: str) -> str:
    cleaned = "".join(ch for ch in ticker.strip().upper() if ch.isalnum() or ch in {".", "-"})
    if not cleaned:
        raise ValueError(f"Invalid ticker symbol: {ticker!r}")
    return cleaned


class MassiveMarketDataClient:
    """Async REST client for Massive market data endpoints."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.massive.com",
        timeout_seconds: float = 15.0,
        *,
        max_retries: int = 2,
        max_retry_sleep_seconds: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("MASSIVE_API_KEY is required for MassiveMarketDataClient")
        self._max_retries = max(0, max_retries)
        self._max_retry_sleep = max(0.05, max_retry_sleep_seconds)
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    async def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.get(path, params=params)
            except httpx.TransportError as exc:
                if attempt < self._max_retries:
                    await asyncio.sleep(min(0.5 * (2**attempt), self._max_retry_sleep))
                    continue
                raise RuntimeError(
                    f"Massive API transport error ({type(exc).__name__}) on {path}"
                ) from None

            if resp.status_code in _RETRYABLE_STATUS_CODES:
                retry_after_hdr = resp.headers.get("Retry-After")
                retry_after_val: float | None = None
                if retry_after_hdr is not None:
                    try:
                        retry_after_val = float(retry_after_hdr)
                    except ValueError:
                        retry_after_val = None

                if (
                    resp.status_code == 429
                    and retry_after_val is not None
                    and retry_after_val > self._max_retry_sleep
                ):
                    raise RuntimeError(
                        f"Massive API rate-limited on {path}: Retry-After={retry_after_val:.1f}s exceeds retry cap"
                    )

                if attempt < self._max_retries:
                    delay = (
                        retry_after_val
                        if retry_after_val is not None
                        else 0.5 * (2**attempt)
                    )
                    await asyncio.sleep(min(max(delay, 0.05), self._max_retry_sleep))
                    continue

            if resp.is_error:
                # Never include request URL/headers in exception strings so secrets cannot leak.
                raise RuntimeError(f"Massive API HTTP {resp.status_code} on {path}")

            return resp.json()

        raise RuntimeError(f"Massive API request exhausted retries on {path}")

    async def get_ticker_details(self, ticker: str) -> dict[str, Any]:
        symbol = _normalize_ticker(ticker)
        data = await self._get(f"/v3/reference/tickers/{symbol}")
        res = data.get("results") or {}
        if not res:
            raise LookupError(f"No ticker details found for {symbol}")
        return {
            "ticker": res.get("ticker", symbol),
            "name": res.get("name"),
            "market": res.get("market"),
            "primary_exchange": res.get("primary_exchange"),
            "market_cap": res.get("market_cap"),
            "description": (res.get("description") or "")[:400],
            "sic_description": res.get("sic_description"),
        }

    async def get_live_quote(self, ticker: str) -> dict[str, Any]:
        symbol = _normalize_ticker(ticker)
        data = await self._get(f"/v2/snapshot/locale/us/markets/stocks/tickers/{symbol}")
        snap = data.get("ticker") or {}
        if not snap:
            raise LookupError(f"No live quote snapshot returned for {symbol}")
        last_trade = snap.get("lastTrade") or {}
        last_quote = snap.get("lastQuote") or {}
        day = snap.get("day") or {}
        prev_day = snap.get("prevDay") or {}

        trade_p = float(last_trade.get("p") or 0)
        day_c = float(day.get("c") or 0)
        day_v = float(day.get("v") or 0)
        prev_c = float(prev_day.get("c") or 0)

        has_live_session = trade_p > 0 or day_c > 0 or day_v > 0
        if not has_live_session and prev_c <= 0:
            raise LookupError(f"No live quote snapshot returned for {symbol}")

        if has_live_session:
            price = trade_p if trade_p > 0 else day_c
            bar = day
            change = snap.get("todaysChange")
            change_pct = snap.get("todaysChangePerc")
            bid = last_quote.get("p") or None
            ask = last_quote.get("P") or None
            updated = snap.get("updated") or None
            session_state = "live"
        else:
            # Overnight (after Massive's 8:30 PM ET reset) day/lastTrade are zeroed and
            # the completed session sits in prevDay.
            price = prev_c
            bar = prev_day
            change = None
            change_pct = None
            bid = None
            ask = None
            updated = None
            session_state = "closed_last_session"

        return {
            "ticker": snap.get("ticker", symbol),
            "market_session": session_state,
            "price": price,
            "todays_change": round(float(change), 4) if change is not None else None,
            "todays_change_pct": round(float(change_pct), 2) if change_pct is not None else None,
            "bid": bid,
            "ask": ask,
            "day_open": bar.get("o"),
            "day_high": bar.get("h"),
            "day_low": bar.get("l"),
            "day_vwap": bar.get("vw"),
            "day_volume": bar.get("v"),
            "prev_close": prev_c if prev_c > 0 else None,
            "updated_ns": updated,
        }

    async def get_daily_bars(self, ticker: str, days: int = 30) -> dict[str, Any]:
        symbol = _normalize_ticker(ticker)
        days = max(2, min(days, 365))
        end_dt = datetime.now(_MARKET_TZ).date()
        # Fetch extra calendar days to cover weekends/holidays and +1 bar for `days` return intervals.
        start_dt = end_dt - timedelta(days=int((days + 1) * 1.6) + 5)
        data = await self._get(
            f"/v2/aggs/ticker/{symbol}/range/1/day/{start_dt.isoformat()}/{end_dt.isoformat()}",
            params={"adjusted": "true", "sort": "asc"},
        )
        raw_bars = (data.get("results") or [])[-(days + 1) :]
        if not raw_bars:
            raise LookupError(f"No daily bars returned for {symbol}")

        closes = [float(b["c"]) for b in raw_bars if b.get("c") is not None]
        if len(closes) < 2:
            return {"ticker": symbol, "bars_count": len(raw_bars), "bars": raw_bars}

        returns = [
            math.log(closes[i] / closes[i - 1])
            for i in range(1, len(closes))
            if closes[i - 1] > 0
        ]
        mean_r = sum(returns) / len(returns) if returns else 0.0
        var_r = sum((r - mean_r) ** 2 for r in returns) / max(1, len(returns) - 1)
        ann_vol_pct = math.sqrt(var_r) * math.sqrt(252) * 100.0
        period_return_pct = ((closes[-1] / closes[0]) - 1.0) * 100.0

        highs = [float(b["h"]) for b in raw_bars if b.get("h") is not None]
        lows = [float(b["l"]) for b in raw_bars if b.get("l") is not None]

        return {
            "ticker": symbol,
            "bars_count": len(raw_bars),
            "return_intervals": len(returns),
            "first_close": round(closes[0], 4),
            "last_close": round(closes[-1], 4),
            "period_return_pct": round(period_return_pct, 2),
            "annualized_realized_vol_pct": round(ann_vol_pct, 2),
            "period_high": max(highs) if highs else None,
            "period_low": min(lows) if lows else None,
        }

    async def get_news(self, ticker: str, limit: int = 5) -> dict[str, Any]:
        symbol = _normalize_ticker(ticker)
        limit = max(1, min(limit, 10))
        data = await self._get(
            "/v2/reference/news",
            params={"ticker": symbol, "limit": limit},
        )
        articles = []
        for item in data.get("results") or []:
            articles.append(
                {
                    "title": item.get("title"),
                    "published_utc": item.get("published_utc"),
                    "publisher": (item.get("publisher") or {}).get("name"),
                    "description": (item.get("description") or "")[:240],
                }
            )
        return {"ticker": symbol, "count": len(articles), "articles": articles}
