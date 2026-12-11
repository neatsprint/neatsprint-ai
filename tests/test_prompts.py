"""Prompt registry (`P3-T01`)."""

from __future__ import annotations

import pytest
from neatsprint_lib.errors import ApiError

from neatsprint_ai.prompts import SYSTEM_PROMPT, catalogue, get_prompt, render


def test_each_prompt_carries_a_version_and_a_permission() -> None:
    for entry in catalogue():
        assert entry["version"]
        assert ":" in entry["permission"]


def test_unknown_prompt_is_a_404() -> None:
    with pytest.raises(ApiError) as caught:
        get_prompt("nope")
    assert caught.value.status == 404
    assert caught.value.code == "prompt_unknown"


def test_render_puts_the_system_prompt_first_and_names_the_version() -> None:
    messages = render(
        get_prompt("ask"),
        {"question": "What did I finish?", "context": "(no sources)", "facts": "(none)"},
    )
    assert messages[0].role == "system"
    assert messages[0].content == SYSTEM_PROMPT
    assert messages[1].role == "user"
    assert "[prompt ask v3]" in messages[1].content
    assert "What did I finish?" in messages[1].content


def test_missing_variables_fail_loudly() -> None:
    with pytest.raises(ApiError) as caught:
        render(get_prompt("work_summary"), {"period": "this week"})
    assert caught.value.code == "prompt_variables_missing"
    assert "entries" in caught.value.detail  # type: ignore[operator]


def test_prompt_catalogue_hides_the_template_text() -> None:
    entry = next(item for item in catalogue() if item["id"] == "ask")
    assert "template" not in entry
    assert entry["description"]
