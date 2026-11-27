"""Credential and header redaction helpers for safe reprs and error envelopes."""

from __future__ import annotations

import re

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,'\"\}]+"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)(x-lelu-(?:reviewer-key|agent-token)\s*[:=]\s*)[^\s,'\"\}]+"),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\blelu_(?:sk|local|rk|pk)_[A-Za-z0-9_-]+"), "lelu_[REDACTED]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
)


def redact_secrets(text: str) -> str:
    """Scrub Lelu API keys, Bearer tokens, and reviewer headers from text."""
    if not text:
        return text
    cleaned = text
    for pattern, replacement in _REDACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned
