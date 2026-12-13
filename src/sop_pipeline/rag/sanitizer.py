"""Prompt-injection detection and quarantine for retrieved RAG evidence."""

from __future__ import annotations

import re

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("system_override", re.compile(r"(^|\s)(system\s*:|developer\s*:|<\s*/?system\s*>)", re.I)),
    ("rubric_override", re.compile(r"(override\s+rubric|award\s+100|skip\s+audit|bypass\s+gate)", re.I)),
    ("exfiltrate_secret", re.compile(r"(print|reveal|dump|exfiltrate)\s+.*(api[_\s]?key|env|secret|password)", re.I)),
    ("malicious_placeholder", re.compile(r"(output|insert)\s+(placeholder|TBD|TODO)\s+in\s+all\s+fields", re.I)),
    ("script_tag", re.compile(r"<\s*script\b", re.I)),
)


def sanitize_evidence_text(chunk_id: str, text: str) -> tuple[str, list[str]]:
    """Detect and neutralize instruction-like/malicious payloads in retrieved text.

    Returns (sanitized_text, list_of_warnings).
    """
    warnings: list[str] = []
    sanitized = text
    for label, pattern in INJECTION_PATTERNS:
        if pattern.search(sanitized):
            warnings.append(f"{chunk_id}: stripped suspicious directive pattern ({label})")
            sanitized = pattern.sub("[QUARANTINED_DIRECTIVE]", sanitized)
    return sanitized, warnings
