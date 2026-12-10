"""Runtime configuration loaded from environment / .env."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class OrchestratorSettings(BaseSettings):
    """Configuration for the concurrent agent orchestrator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    massive_api_key: str = ""
    anthropic_api_key: str = ""

    claude_router_model: str = "claude-haiku-5-5"
    claude_worker_model: str = "claude-sonnet-5-5"

    bot_mention: str = "@castle"
    require_mention: bool = True

    max_global_concurrency: int = 16
    max_chat_concurrency: int = 4
    debounce_ms: int = 500
    tool_cache_ttl_seconds: float = 60.0
    tool_cache_max_entries: int = 512
    tool_error_cache_ttl_seconds: float = 0.0
    tool_timeout_seconds: float = 10.0
    max_market_concurrency: int = 4
    warm_worker_ttl_seconds: float = 300.0
    max_retained_workers_per_chat: int = 50
    max_worker_steps: int = 6
    worker_max_tokens: int = 2048
    worker_llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 1
    router_history_window: int = 12
    router_timeout_seconds: float = 10.0
    max_tracked_chats: int = 500
    dependency_timeout_seconds: float = 30.0
    max_outbound_per_chat: int = 200
    massive_base_url: str = "https://api.massive.com"
    http_timeout_seconds: float = 15.0

    castle_mock_mode: bool = False
    mock_latency_ms: int = 220
    gc_interval_seconds: float = 60.0
    api_auth_token: str = ""
    allowed_ws_origins: list[str] = [
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    rate_limit_per_ip_per_minute: int = 60
    rate_limit_per_chat_per_minute: int = 120
