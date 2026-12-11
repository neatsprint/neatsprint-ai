"""Request and response shapes for the AI API (`P3-T01`)."""

from __future__ import annotations

from datetime import date
from uuid import UUID

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=8000)
    prompt_id: str = Field(default="ask", max_length=40)


class AskResponse(BaseModel):
    answer: str
    action: str
    prompt_version: str
    provider: str
    model: str
    usage: dict[str, int]
    redactions: int
    tools: list[str]
    sources: list[str]
    audit_id: str
    latency_ms: int


class UsageOut(BaseModel):
    today_requests: int
    today_tokens: int
    month_tokens: int
    daily_request_limit: int
    monthly_token_limit: int


class SwitchRequest(BaseModel):
    enabled: bool
    reason: str | None = Field(default=None, max_length=500)


class SwitchOut(BaseModel):
    enabled: bool
    daily_requests: int | None = None
    monthly_tokens: int | None = None
    disabled_reason: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int | None = Field(default=None, ge=1, le=50)
    min_score: float | None = Field(default=None, ge=0.0, le=1.0)
    sources: list[str] | None = None


class SummaryRequest(BaseModel):
    from_date: date | None = None
    to_date: date | None = None
    focus: str | None = Field(default=None, max_length=200)


class DraftRequest(BaseModel):
    brief: str = Field(min_length=3, max_length=2000)
    project_id: UUID | None = None


class ConfirmRequest(BaseModel):
    project_id: UUID | None = None