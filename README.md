# Castle Concurrent Agent Orchestrator

`castle-orchestrator` is a concurrent multi-agent runtime for multi-user investing group chats. Messages without `@castle` stay in a sliding `N=12` room-context cache with zero LLM calls, while `@castle` requests pass through a `500ms` per-sender debounce and a thin Haiku `IngressRouter` to isolated Sonnet `TaskWorker` actors. Workers execute in parallel, absorb mid-flight `ADDITIVE` and `PIVOT` edits, deduplicate overlapping Massive market-data requests through an `asyncio.shield` single-flight cache, and commit answers through a per-chat `EgressSequencer` with causal `depends_on` barriers and atomic revision fencing.

---

## Quickstart

### 1. Install & Configure

Requires Python 3.12+.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Set ANTHROPIC_API_KEY and MASSIVE_API_KEY in .env for live API mode
```

### 2. Run Offline Test Suite (No API Keys Required)

```bash
.venv/bin/pytest -v
```

Runs 78 deterministic tests across 11 modules using scripted LLM and market-data mocks with explicit `asyncio.Event` pause gates.

### 3. Launch the Web UI (`http://localhost:8000`)

```bash
# Offline mock mode (no API keys required):
CASTLE_MOCK_MODE=1 .venv/bin/uvicorn castle_orchestrator.api.server:app --reload

# Live API mode (uses ANTHROPIC_API_KEY and MASSIVE_API_KEY from .env):
.venv/bin/uvicorn castle_orchestrator.api.server:app --reload
```

Open `http://localhost:8000` for the split-screen multi-speaker group chat, concurrency swimlanes, mid-flight task controls (`+ Add`, `Pivot`, `Cancel`, `Spoof Cancel`, `Reply / Extend`), WebSocket event stream (`WS /ws/{chat_id}`), and session telemetry view (`GET /analytics`).

### 4. Run Live Smoke, Router Evaluation & Burst Harness

The scripts below run against live Anthropic and Massive endpoints when `.env` keys are configured:

```bash
# End-to-end live Claude + Massive smoke run
.venv/bin/python scripts/live_smoke.py

# 24-case live router evaluation across 10 routing categories
.venv/bin/python evals/router_eval.py

# 12-message burst harness (mock delays by default; pass --live for real APIs)
.venv/bin/python benchmarks/run_benchmark.py
.venv/bin/python benchmarks/run_benchmark.py --live
```

---

## Configuration

Environment variables loaded via `OrchestratorSettings` (`src/castle_orchestrator/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` / `MASSIVE_API_KEY` | `""` | API credentials (required unless `CASTLE_MOCK_MODE=1`) |
| `CLAUDE_ROUTER_MODEL` / `CLAUDE_WORKER_MODEL` | `claude-haiku-5-5` / `claude-sonnet-5-5` | Router and worker model IDs |
| `BOT_MENTION` / `REQUIRE_MENTION` | `@castle` / `1` (`True`) | Wake-word gate skipping unmentioned room chatter |
| `MAX_CHAT_CONCURRENCY` / `MAX_GLOBAL_CONCURRENCY` | `4` / `16` | Per-chat and process-wide worker limits |
| `DEBOUNCE_MS` | `500` | Per-`(chat_id, sender_id)` trailing debounce window (`0` disables) |
| `TOOL_CACHE_TTL_SECONDS` / `WARM_WORKER_TTL_SECONDS` | `60.0` / `300.0` | Default cache TTL and warm worker retention window |
| `CASTLE_MOCK_MODE` / `MOCK_LATENCY_MS` | `0` / `220` | Run server against local mock providers |
| `API_AUTH_TOKEN` | `""` | Optional Bearer token for HTTP and WebSocket routes |

---

## Repository Map

```text
castle-orchestrator/
├── README.md                              # Setup, usage, configuration, and repo layout
├── docs/
│   └── walkthrough.html                   # Interactive architecture & concurrency walkthrough deck
├── pyproject.toml                         # Package metadata & dependencies (Python >=3.12)
├── .env.example                           # Environment variable template
├── src/castle_orchestrator/
│   ├── config.py                          # OrchestratorSettings (pydantic-settings)
│   ├── models.py                          # Domain models (ChatMessage, TaskHandle, RouterDecision, etc.)
│   ├── events.py                          # Synchronous per-chat ring-buffered EventBus
│   ├── analytics.py                       # Session event, token, and cache counter aggregation
│   ├── engine/
│   │   ├── orchestrator.py                # ChatOrchestrator (@castle gate, debounce, route lock, GC)
│   │   ├── router.py                      # Thin IngressRouter (N=12 message cache + fallbacks)
│   │   ├── worker.py                      # Isolated TaskWorker actor (ADDITIVE/PIVOT, extend, tokens)
│   │   ├── egress.py                      # EgressSequencer (depends_on barriers + revision fencing)
│   │   └── peer_directory.py              # COMPLETED-only PeerContextDirectory for warm workers
│   ├── tools/
│   │   ├── single_flight.py               # asyncio.shield request coalescing + bounded LRU/TTL cache
│   │   └── market_tools.py                # Massive market tools + peer query tool registry
│   ├── providers/
│   │   ├── base.py                        # LLMClient and MarketDataClient protocols
│   │   ├── claude.py                      # Anthropic client (JSON history encoding + prompt caching)
│   │   ├── massive.py                     # Massive REST client (Bearer auth, retries, daily vol stats)
│   │   └── mock.py                        # ScriptedLLMClient + FakeMarketDataClient for tests & mock UI
│   └── api/
│       ├── server.py                      # FastAPI + WebSocket server, optional auth & rate limiting
│       └── static/index.html              # Single-file group chat, swimlanes & analytics UI
├── tests/                                 # 78 deterministic offline tests across 11 modules
├── evals/
│   └── router_eval.py                     # 24-case live router evaluation
├── scripts/
│   └── live_smoke.py                      # End-to-end live Claude + Massive smoke script
└── benchmarks/
    └── run_benchmark.py                   # 12-message serial vs. concurrent burst harness
```
