"""FastAPI + WebSocket server exposing the concurrent orchestrator.

Security & Production Notes (Local Demo vs. Production):
- In local demo mode, `sender_id` and `sender_name` are accepted from the
  request body so a single browser/script can simulate multiple group-chat users.
  In production, user identity MUST come from signed platform webhooks
  (e.g., Slack/Discord request signatures) and never from client JSON fields.
- When `API_AUTH_TOKEN` is configured, all `/chats/*` HTTP and `/ws/*` routes
  require constant-time Bearer token auth (`Authorization: Bearer <token>` or
  `?token=<token>` on WebSockets). Production deployments should additionally
  enforce per-chat tenant membership ACLs.
"""

from __future__ import annotations

import asyncio
import hmac
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
    status,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from castle_orchestrator.config import OrchestratorSettings
from castle_orchestrator.engine.orchestrator import ChatOrchestrator
from castle_orchestrator.models import ChatMessage, OutboundMessage, TaskHandle
from castle_orchestrator.providers.claude import ClaudeLLMClient
from castle_orchestrator.providers.massive import MassiveMarketDataClient
from castle_orchestrator.providers.mock import FakeMarketDataClient, build_demo_mock_llm


class PostMessageRequest(BaseModel):
    """HTTP payload to inject a group chat message."""

    sender_id: str = Field(min_length=1, max_length=64)
    sender_name: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)
    reply_to_message_id: str | None = Field(default=None, max_length=64)


class PostMessageResponse(BaseModel):
    """Acknowledgement returned upon message ingestion."""

    message_id: str
    chat_id: str
    status: str = "accepted"


class _SlidingWindowRateLimiter:
    """In-memory per-key 60-second sliding window rate limiter."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int) -> bool:
        if limit <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self._window
        q = self._hits[key]
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    def reset(self) -> None:
        self._hits.clear()


class RuntimeContainer:
    """Holds singleton orchestrator, settings, rate limiter, and provider references."""

    settings: OrchestratorSettings = OrchestratorSettings()
    orchestrator: ChatOrchestrator | None = None
    claude_client: ClaudeLLMClient | None = None
    massive_client: MassiveMarketDataClient | None = None
    mode: str = "unconfigured"
    rate_limiter: _SlidingWindowRateLimiter = _SlidingWindowRateLimiter()


runtime = RuntimeContainer()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = OrchestratorSettings()
    runtime.settings = settings
    runtime.rate_limiter.reset()

    if settings.castle_mock_mode:
        mock_delay_s = max(0.0, settings.mock_latency_ms / 1000.0)
        runtime.claude_client = None
        runtime.massive_client = None
        runtime.orchestrator = ChatOrchestrator(
            llm_client=build_demo_mock_llm(
                step_delay_s=mock_delay_s,
                bot_mention=settings.bot_mention,
            ),
            market_client=FakeMarketDataClient(default_delay=mock_delay_s),
            settings=settings,
        )
        runtime.mode = "mock"
    elif settings.anthropic_api_key and settings.massive_api_key:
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
        runtime.claude_client = claude
        runtime.massive_client = massive
        runtime.orchestrator = ChatOrchestrator(
            llm_client=claude,
            market_client=massive,
            settings=settings,
        )
        runtime.mode = "live"
    else:
        runtime.claude_client = None
        runtime.massive_client = None
        runtime.orchestrator = None
        runtime.mode = "unconfigured"

    gc_task: asyncio.Task[None] | None = None
    if runtime.orchestrator is not None and settings.gc_interval_seconds > 0:
        async def _periodic_gc(interval_s: float) -> None:
            while True:
                await asyncio.sleep(interval_s)
                if runtime.orchestrator is not None:
                    runtime.orchestrator.gc_stale_state()

        gc_task = asyncio.create_task(_periodic_gc(settings.gc_interval_seconds))

    try:
        yield
    finally:
        if gc_task is not None and not gc_task.done():
            gc_task.cancel()
            with suppress(asyncio.CancelledError):
                await gc_task
        if runtime.orchestrator is not None:
            await runtime.orchestrator.shutdown()
        if runtime.massive_client is not None:
            await runtime.massive_client.close()
        if runtime.claude_client is not None:
            await runtime.claude_client.close()
        runtime.orchestrator = None
        runtime.massive_client = None
        runtime.claude_client = None
        runtime.mode = "unconfigured"


app = FastAPI(
    title="Castle Concurrent Agent Orchestrator",
    version="0.1.0",
    lifespan=lifespan,
)


def _extract_bearer(header_val: str | None) -> str:
    if not header_val:
        return ""
    parts = header_val.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return ""


def _require_http_auth(request: Request) -> None:
    expected = runtime.settings.api_auth_token
    if not expected:
        return
    token = _extract_bearer(request.headers.get("authorization"))
    if not token or not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid Bearer token",
        )


def _require_ws_auth_and_origin(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if origin is not None:
        allowed = {o.rstrip("/") for o in runtime.settings.allowed_ws_origins}
        if origin.rstrip("/") not in allowed:
            raise WebSocketException(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Origin not allowed",
            )

    expected = runtime.settings.api_auth_token
    if not expected:
        return
    token = _extract_bearer(websocket.headers.get("authorization")) or (
        websocket.query_params.get("token") or ""
    )
    if not token or not hmac.compare_digest(token, expected):
        raise WebSocketException(
            code=status.WS_1008_POLICY_VIOLATION,
            reason="Unauthorized",
        )


def _require_orchestrator_http() -> ChatOrchestrator:
    if runtime.orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Orchestrator not initialized (configure ANTHROPIC_API_KEY and MASSIVE_API_KEY, "
                "or set CASTLE_MOCK_MODE=1)"
            ),
        )
    return runtime.orchestrator


def _require_orchestrator_ws() -> ChatOrchestrator:
    if runtime.orchestrator is None:
        raise WebSocketException(
            code=status.WS_1013_TRY_AGAIN_LATER,
            reason="Orchestrator not ready",
        )
    return runtime.orchestrator


_STATIC_INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def demo_ui() -> FileResponse:
    """Serve the zero-build split-screen group chat + live telemetry UI."""
    return FileResponse(_STATIC_INDEX)


@app.get("/health")
async def health() -> dict[str, Any]:
    """Liveness probe plus readiness flag and telemetry stats."""
    orch = runtime.orchestrator
    return {
        "status": "alive",
        "ready": orch is not None,
        "mode": runtime.mode,
        "cache_stats": orch.cache.stats.to_dict() if orch is not None else None,
        "dropped_events": orch.events.dropped_events if orch is not None else 0,
    }


@app.get("/ready")
async def readiness() -> dict[str, Any]:
    """Readiness probe returning 503 when orchestrator is unconfigured."""
    _require_orchestrator_http()
    return {"status": "ready", "mode": runtime.mode}


@app.post("/admin/cache/clear")
async def clear_cache(request: Request) -> dict[str, Any]:
    """Clear the single-flight market cache so demo runs trigger fresh upstream calls."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()
    orch.cache.clear()
    return {"status": "cleared", "cache_stats": orch.cache.stats.to_dict()}


@app.get("/analytics")
async def get_analytics(
    request: Request,
    chat_id: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return impact, cache savings, LLM savings, and warm swarm specialist analytics."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()
    return orch.get_analytics(chat_id=chat_id)


@app.post(
    "/chats/{chat_id}/messages",
    response_model=PostMessageResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def post_message(
    chat_id: str,
    body: PostMessageRequest,
    request: Request,
) -> PostMessageResponse:
    """Ingest a group-chat message asynchronously without blocking on routing LLM latency."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()

    client_ip = request.client.host if request.client else "unknown"
    if not runtime.rate_limiter.allow(
        f"ip:{client_ip}", runtime.settings.rate_limit_per_ip_per_minute
    ):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Per-IP rate limit exceeded",
        )
    if not runtime.rate_limiter.allow(
        f"chat:{chat_id}", runtime.settings.rate_limit_per_chat_per_minute
    ):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Per-chat rate limit exceeded",
        )

    msg = ChatMessage(
        chat_id=chat_id,
        sender_id=body.sender_id,
        sender_name=body.sender_name,
        text=body.text,
        reply_to_message_id=body.reply_to_message_id,
    )
    orch.ingest_message_background(msg)
    return PostMessageResponse(message_id=msg.id, chat_id=chat_id)


@app.get("/chats/{chat_id}/outbound", response_model=list[OutboundMessage])
async def get_outbound(
    chat_id: str,
    request: Request,
    after_seq: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[OutboundMessage]:
    """Return committed outbound messages in causal chat_seq order with cursor pagination."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()
    messages = orch.get_chat_outbound(chat_id)
    if after_seq > 0:
        messages = [m for m in messages if m.chat_seq > after_seq]
    return messages[:limit]


@app.get("/chats/{chat_id}/tasks", response_model=list[TaskHandle])
async def get_tasks(chat_id: str, request: Request) -> list[TaskHandle]:
    """Return compact TaskHandles for active and recent workers in a chat."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()
    return orch.get_task_handles(chat_id)


@app.post("/chats/{chat_id}/clear")
async def clear_chat(chat_id: str, request: Request) -> dict[str, Any]:
    """Clear workers, outbound replies, and telemetry history for one specific chat."""
    _require_http_auth(request)
    orch = _require_orchestrator_http()
    res = await orch.clear_chat(chat_id)
    return {"status": "cleared", "chat_id": chat_id, **res}


@app.websocket("/ws/{chat_id}")
async def websocket_telemetry(websocket: WebSocket, chat_id: str) -> None:
    """Stream real-time telemetry events for a chat with disconnect detection and seq dedup."""
    _require_ws_auth_and_origin(websocket)
    orch = _require_orchestrator_ws()
    await websocket.accept()
    try:
        async with orch.events.subscribe(chat_id=chat_id) as queue:
            last_sent_seq = 0
            for past in orch.events.history(chat_id=chat_id)[-50:]:
                await websocket.send_json(past.model_dump(mode="json"))
                last_sent_seq = max(last_sent_seq, past.seq)

            recv_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(websocket.receive())
            queue_task: asyncio.Task[Any] = asyncio.create_task(queue.get())
            try:
                while True:
                    done, _pending = await asyncio.wait(
                        {recv_task, queue_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if recv_task in done:
                        frame = recv_task.result()
                        if frame.get("type") == "websocket.disconnect":
                            break
                        recv_task = asyncio.create_task(websocket.receive())

                    if queue_task in done:
                        event = queue_task.result()
                        queue_task = asyncio.create_task(queue.get())
                        if event.seq <= last_sent_seq:
                            continue
                        last_sent_seq = event.seq
                        await websocket.send_json(event.model_dump(mode="json"))
            finally:
                for task in (recv_task, queue_task):
                    if not task.done():
                        task.cancel()
                        with suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                            await task
    except (WebSocketDisconnect, RuntimeError, ConnectionError):
        return
