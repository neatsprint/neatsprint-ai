"""PII scrubbing rules (`P3-T10`)."""

from __future__ import annotations

from neatsprint_ai.services.pii import scrub, scrub_text


def test_email_addresses_are_removed_and_counted() -> None:
    result = scrub("Ping mia.chen@acme-labs.com about the release, not mia@example.org.")
    assert "mia.chen@acme-labs.com" not in result.text
    assert "mia@example.org" not in result.text
    assert result.text.count("[email]") == 2
    assert result.counts["email"] == 2


def test_provider_keys_and_tokens_are_removed() -> None:
    text = (
        "key sk-abcdefghijklmnopqrstuvwx and ghp_abcdefghijklmnopqrstuvwxyz0123456789 "
        "and Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456"
    )
    scrubbed = scrub_text(text)
    assert "sk-abcdefghijklmnop" not in scrubbed
    assert "ghp_" not in scrubbed
    assert "Bearer abcdef" not in scrubbed
    assert "[api_key]" in scrubbed
    assert "[bearer_token]" in scrubbed


def test_card_numbers_and_phones_are_removed() -> None:
    scrubbed = scrub_text("Card 4111 1111 1111 1111, call +94 71 234 5678.")
    assert "4111" not in scrubbed
    assert "5678" not in scrubbed
    assert "[card_number]" in scrubbed
    assert "[phone]" in scrubbed


def test_url_credentials_are_removed_before_emails() -> None:
    scrubbed = scrub_text("See https://laksiri:hunter2@internal.example.com/report")
    assert "hunter2" not in scrubbed
    assert scrubbed.startswith("See [url_credentials]")


def test_ip_addresses_are_removed() -> None:
    scrubbed = scrub_text("server 10.20.30.40 refused the connection")
    assert "10.20.30.40" not in scrubbed
    assert "[ip_address]" in scrubbed


def test_ordinary_sentences_survive_untouched() -> None:
    text = "Summarise sprint 14: 3 items moved to Done, 2 remain in review."
    result = scrub(text)
    assert result.text == text
    assert result.redactions == 0


def test_redactions_counter_sums_categories() -> None:
    result = scrub("write to a@b.co or 192.168.0.1")
    assert result.redactions == 2
