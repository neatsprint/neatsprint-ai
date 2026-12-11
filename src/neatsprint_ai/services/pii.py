"""PII scrubbing before anything leaves the platform (`P3-T10`).

Scrubbing runs twice: on the prompt before it reaches a provider, and on the answer before it is
stored in the audit log or returned to a client. The rules are deliberately conservative — a
missed email address is a privacy incident, a slightly clumsy sentence is not.

Redaction is by category with a stable marker, so a reader can tell *that* something was removed
without learning what it was.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Order matters: secrets are removed before generic digit runs, and URLs with embedded
# credentials before plain e-mail addresses (which they contain).
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "url_credentials",
        re.compile(r"\b(?P<scheme>(?:https?|ftp))://[^/\s:@]+:[^/\s@]+@", re.IGNORECASE),
    ),
    (
        "api_key",
        re.compile(
            r"\b(?:sk-[A-Za-z0-9_-]{16,}"
            r"|ghp_[A-Za-z0-9]{20,}"
            r"|github_pat_[A-Za-z0-9_]{20,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*", re.IGNORECASE),
    ),
    (
        "card_number",
        re.compile(r"\b(?:\d[ -]?){13,19}\d\b"),
    ),
    (
        "email",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone",
        re.compile(r"(?<![\w+])\+?\d{1,3}[\s.-]?\(?\d{2,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)"),
    ),
    (
        "ip_address",
        re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ),
)


@dataclass(frozen=True, slots=True)
class ScrubResult:
    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redactions(self) -> int:
        return sum(self.counts.values())


def scrub(text: str) -> ScrubResult:
    """Replace PII with `[category]` markers and count what was removed."""
    counts: dict[str, int] = {}
    scrubbed = text
    for name, pattern in _RULES:
        def _replace(match: re.Match[str], marker: str = name) -> str:
            counts[marker] = counts.get(marker, 0) + 1
            return f"[{marker}]"

        scrubbed = pattern.sub(_replace, scrubbed)
    return ScrubResult(text=scrubbed, counts=counts)


def scrub_text(text: str) -> str:
    """Convenience for call sites that only need the redacted string."""
    return scrub(text).text
