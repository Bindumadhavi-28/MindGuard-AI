"""Context-window token budgeting, dynamic output caps, and truncation checks."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TokenBudget:
    """Computed token budget for an LLM invocation."""

    context_window: int
    estimated_prompt_tokens: int
    safety_cushion: int
    max_output_tokens: int
    fits_context: bool


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3.8 chars/token + overhead)."""
    if not text:
        return 0
    return math.ceil(len(text) / 3.8) + 8


def compute_token_budget(
    prompt_text: str,
    context_window: int = 8192,
    safety_cushion: int = 512,
    preferred_output_cap: int = 2400,
    min_output_tokens: int = 400,
) -> TokenBudget:
    """Calculate dynamic max_tokens leaving a safety cushion against context overflow."""
    prompt_tokens = estimate_tokens(prompt_text)
    remaining = context_window - prompt_tokens - safety_cushion
    max_out = min(preferred_output_cap, max(0, remaining))
    fits = remaining >= min_output_tokens
    return TokenBudget(
        context_window=context_window,
        estimated_prompt_tokens=prompt_tokens,
        safety_cushion=safety_cushion,
        max_output_tokens=max_out,
        fits_context=fits,
    )


def fit_evidence_to_budget(
    evidence_texts: list[str],
    base_prompt_tokens: int,
    context_window: int = 8192,
    safety_cushion: int = 512,
    reserved_output_tokens: int = 1800,
) -> list[str]:
    """Select as many ranked evidence blocks as fit cleanly inside the input token budget."""
    max_evidence_tokens = max(0, context_window - base_prompt_tokens - safety_cushion - reserved_output_tokens)
    selected: list[str] = []
    used = 0
    for block in evidence_texts:
        cost = estimate_tokens(block)
        if used + cost <= max_evidence_tokens:
            selected.append(block)
            used += cost
        else:
            break
    return selected


def detect_truncation(raw_text: str, finish_reason: str | None = None) -> bool:
    """Detect response truncation via finish_reason or unbalanced JSON delimiters."""
    if finish_reason and finish_reason.lower() in {"length", "max_tokens"}:
        return True
    stripped = raw_text.strip()
    if not stripped:
        return True
    if stripped.startswith("{") and not stripped.endswith("}"):
        return True
    return stripped.count("{") != stripped.count("}")
