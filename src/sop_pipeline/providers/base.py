"""Base LLM provider contract and error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


class ProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class ProviderConfigError(ProviderError):
    """Raised when provider credentials or configuration are invalid."""


class ProviderTimeoutError(ProviderError):
    """Raised when a provider call times out."""


class RetryExhaustedError(ProviderError):
    """Raised when transient provider retries are exhausted."""


@dataclass(frozen=True)
class ProviderResponse:
    """Normalized response returned by any LLM provider."""

    raw_text: str
    finish_reason: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    attempts: int = 1


class LLMProvider(ABC):
    """Abstract interface implemented by GroqProvider and MockProvider."""

    name: str
    model: str

    @abstractmethod
    def complete_json(
        self,
        *,
        chapter_id: str,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        evidence_ids: list[str] | None = None,
    ) -> ProviderResponse:
        """Generate a JSON string response for a chapter generation or repair stage."""
