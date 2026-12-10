"""Core domain models for the concurrent chat orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    """Generate a compact readable identifier with a domain prefix."""
    return f"{prefix}_{uuid4().hex[:10]}"


class ChatMessage(BaseModel):
    """Inbound group-chat message."""

    id: str = Field(default_factory=lambda: new_id("msg"))
    chat_id: str
    sender_id: str
    sender_name: str
    text: str
    timestamp: datetime = Field(default_factory=utc_now)
    reply_to_message_id: str | None = None


class TaskStatus(str, Enum):
    """Lifecycle states for an isolated TaskWorker actor."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    AMENDING = "AMENDING"
    DRAFTING = "DRAFTING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in {TaskStatus.COMPLETED, TaskStatus.CANCELLED, TaskStatus.FAILED}


class AmendmentKind(str, Enum):
    """How a mid-flight amendment alters a running task's context."""

    ADDITIVE = "ADDITIVE"
    PIVOT = "PIVOT"


class Amendment(BaseModel):
    """A mid-flight modification to an active TaskWorker."""

    id: str = Field(default_factory=lambda: new_id("amd"))
    message_id: str
    sender_id: str
    sender_name: str
    text: str
    kind: AmendmentKind
    revision: int
    tickers: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=utc_now)


class TaskHandle(BaseModel):
    """Compact task descriptor visible to the thin IngressRouter.

    Deliberately excludes raw tool payloads and full reasoning traces to avoid
    turning the router into a Hayekian context bottleneck.
    """

    task_id: str
    chat_id: str
    owner_id: str
    owner_name: str
    origin_message_id: str
    last_outbound_message_id: str | None = None
    related_message_ids: list[str] = Field(default_factory=list)
    status: TaskStatus
    revision: int = 1
    topic: str
    tickers: list[str] = Field(default_factory=list)
    summary: str = ""
    depends_on: list[str] = Field(default_factory=list)
    token_usage: dict[str, int] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class RouterActionType(str, Enum):
    """Action types produced by the IngressRouter."""

    NEW_TASK = "NEW_TASK"
    AMEND_TASK = "AMEND_TASK"
    EXTEND_TASK = "EXTEND_TASK"
    CANCEL_TASK = "CANCEL_TASK"
    DIRECT_REPLY = "DIRECT_REPLY"
    IGNORE = "IGNORE"


class RouterAction(BaseModel):
    """A single routed operation derived from an inbound message."""

    action: RouterActionType
    target_task_id: str | None = None
    amendment_kind: AmendmentKind | None = None
    topic: str = ""
    tickers: list[str] = Field(default_factory=list)
    depends_on: list[str] = Field(default_factory=list)
    prompt: str = ""
    direct_reply_text: str | None = None
    reason: str = ""


class RouterDecision(BaseModel):
    """Structured output from IngressRouter supporting multi-intent messages."""

    actions: list[RouterAction]
    reasoning: str = ""
    skipped_invalid_actions: list[dict[str, Any]] = Field(default_factory=list)
    used_fallback: bool = False
    token_usage: dict[str, int] = Field(default_factory=dict)


class OutboundMessage(BaseModel):
    """Coherent outbound message committed by EgressSequencer."""

    id: str = Field(default_factory=lambda: new_id("out"))
    chat_id: str
    chat_seq: int = 0
    task_id: str
    revision: int = 1
    reply_to_message_id: str | None = None
    target_sender_name: str = ""
    text: str
    is_ack: bool = False
    timestamp: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TelemetryEvent(BaseModel):
    """Structured event emitted across the orchestrator for observability & UI."""

    id: str = Field(default_factory=lambda: new_id("evt"))
    seq: int = 0
    event_type: str
    chat_id: str
    task_id: str | None = None
    revision: int | None = None
    timestamp: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)
