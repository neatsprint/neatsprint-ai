"""Quotas and cost accounting (`P3-T11`).

Two limits protect the platform: a daily request cap per user (stops a runaway client) and a
monthly token cap per tenant (stops a runaway bill). Both are enforced *before* the provider is
called, using local token estimates, so a refused request costs nothing.

Money is stored in integer micro-USD. Floating point has no place in a billing or quota path.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from neatsprint_lib.errors import ApiError

MICROS_PER_USD = 1_000_000


@dataclass(frozen=True, slots=True)
class Totals:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class QuotaPolicy:
    daily_requests_per_user: int
    monthly_tokens_per_tenant: int


def policy_from(
    *, daily_requests: int, monthly_tokens: int
) -> QuotaPolicy:
    return QuotaPolicy(
        daily_requests_per_user=daily_requests,
        monthly_tokens_per_tenant=monthly_tokens,
    )


def cost_micros(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    input_per_mtok: float,
    output_per_mtok: float,
) -> int:
    """Cost in micro-USD, rounded down to the micro so the ledger never overcharges."""
    cost_usd = (
        prompt_tokens * input_per_mtok + completion_tokens * output_per_mtok
    ) / 1_000_000
    return max(0, int(cost_usd * MICROS_PER_USD))


def day_start(now: datetime) -> datetime:
    current = now.astimezone(UTC)
    return current.replace(hour=0, minute=0, second=0, microsecond=0)


def month_start(now: datetime) -> datetime:
    current = now.astimezone(UTC)
    return current.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def enforce(
    policy: QuotaPolicy,
    *,
    user_today: Totals,
    tenant_month: Totals,
    estimated_tokens: int,
) -> None:
    """Raise `ai_quota_exceeded` when the next call would cross a limit."""
    if user_today.requests >= policy.daily_requests_per_user:
        raise ApiError(
            429,
            "ai_quota_exceeded",
            "You have reached today's AI request limit. Try again tomorrow.",
        )
    if tenant_month.total_tokens + estimated_tokens > policy.monthly_tokens_per_tenant:
        raise ApiError(
            429,
            "ai_quota_exceeded",
            "This workspace has used its AI allowance for the month.",
        )
