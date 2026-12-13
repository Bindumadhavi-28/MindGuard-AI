"""Groq Cloud Llama LLM provider with retry, backoff, timeout, and JSON mode."""

from __future__ import annotations

import random
import time

from groq import APIConnectionError, APITimeoutError, Groq, InternalServerError, RateLimitError

from sop_pipeline.providers.base import (
    LLMProvider,
    ProviderConfigError,
    ProviderResponse,
    ProviderTimeoutError,
    RetryExhaustedError,
)


class GroqProvider(LLMProvider):
    """Production Groq / Llama provider."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ProviderConfigError(
                "GROQ_API_KEY is required when using --provider groq. "
                "Set GROQ_API_KEY in .env or run with --provider mock."
            )
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.client = Groq(api_key=api_key, timeout=timeout_seconds)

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
        last_exc: Exception | None = None
        total_attempts = self.max_retries + 1

        for attempt in range(1, total_attempts + 1):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                )
                choice = completion.choices[0]
                usage = completion.usage
                return ProviderResponse(
                    raw_text=choice.message.content or "",
                    finish_reason=choice.finish_reason or "stop",
                    model=completion.model or self.model,
                    prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                    completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                    attempts=attempt,
                )
            except APITimeoutError as exc:
                last_exc = ProviderTimeoutError(f"{chapter_id} ({stage}) timed out: {exc}")
            except (RateLimitError, APIConnectionError, InternalServerError) as exc:
                last_exc = exc

            if attempt < total_attempts:
                backoff = (0.5 * (2 ** (attempt - 1))) + random.uniform(0.0, 0.25)
                time.sleep(backoff)

        raise RetryExhaustedError(
            f"Groq provider exhausted {total_attempts} attempt(s) for {chapter_id} ({stage}): {last_exc}"
        ) from last_exc
