"""Quotas and cost accounting (`P3-T11`)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from neatsprint_lib.errors import ApiError

from neatsprint_ai.services.quota import (
    MICROS_PER_USD,
    Totals,
    cost_micros,
    day_start,
    enforce,
    month_start,
    policy_from,
)

POLICY = policy_from(daily_requests=3, monthly_tokens=1_000)


def test_cost_is_in_integer_micro_dollars() -> None:
    # 1M input tokens at $3/Mtok and 1M output at $15/Mtok = $18.
    assert (
        cost_micros(1_000_000, 1_000_000, input_per_mtok=3.0, output_per_mtok=15.0)
        == 18 * MICROS_PER_USD
    )


def test_cost_never_goes_negative() -> None:
    assert cost_micros(-5, -5, input_per_mtok=1.0, output_per_mtok=1.0) == 0


def test_free_provider_costs_nothing() -> None:
    assert cost_micros(10_000, 10_000, input_per_mtok=0.0, output_per_mtok=0.0) == 0


def test_daily_request_cap_stops_the_fourth_call() -> None:
    enforce(POLICY, user_today=Totals(requests=2), tenant_month=Totals(), estimated_tokens=1)
    with pytest.raises(ApiError) as caught:
        enforce(POLICY, user_today=Totals(requests=3), tenant_month=Totals(), estimated_tokens=1)
    assert caught.value.status == 429
    assert caught.value.code == "ai_quota_exceeded"


def test_monthly_token_cap_counts_the_pending_request() -> None:
    enforce(
        POLICY,
        user_today=Totals(),
        tenant_month=Totals(prompt_tokens=900),
        estimated_tokens=100,
    )
    with pytest.raises(ApiError):
        enforce(
            POLICY,
            user_today=Totals(),
            tenant_month=Totals(prompt_tokens=950),
            estimated_tokens=100,
        )


def test_windows_start_at_utc_boundaries() -> None:
    moment = datetime(2026, 12, 11, 15, 42, 7, tzinfo=UTC)
    assert day_start(moment) == datetime(2026, 12, 11, 0, 0, 0, tzinfo=UTC)
    assert month_start(moment) == datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)


def test_totals_add_both_token_directions() -> None:
    assert Totals(prompt_tokens=3, completion_tokens=4).total_tokens == 7
