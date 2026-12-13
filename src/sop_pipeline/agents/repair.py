"""RepairAgent: targeted field-level repair within bounded retry budget."""

from __future__ import annotations

import json
from dataclasses import dataclass

from sop_pipeline.agents.generator import build_generation_prompts, parse_chapter_json
from sop_pipeline.agents.validator import DeterministicValidator
from sop_pipeline.config import ChapterSpec, PipelineConfig
from sop_pipeline.models import (
    EvidenceChunk,
    RetrievalBundle,
    SOPChapterContent,
    ValidationResult,
)
from sop_pipeline.providers.base import LLMProvider
from sop_pipeline.tokens import compute_token_budget


@dataclass
class RepairOutcome:
    """Result after exhausting or succeeding within the targeted repair budget."""

    chapter: SOPChapterContent | None
    validation: ValidationResult | None
    repair_attempts: int
    raw_text: str
    error_message: str


class RepairAgent:
    """Performs bounded, diagnostic-driven repair without overwriting unrelated chapters."""

    def __init__(
        self,
        provider: LLMProvider,
        validator: DeterministicValidator,
        config: PipelineConfig,
    ) -> None:
        self.provider = provider
        self.validator = validator
        self.config = config

    def repair(
        self,
        spec: ChapterSpec,
        bundle: RetrievalBundle,
        canonical_emergency_rule: str,
        source_catalog: dict[str, EvidenceChunk],
        prior_raw_text: str,
        prior_parse_error: str,
        prior_validation: ValidationResult | None,
    ) -> RepairOutcome:
        current_raw = prior_raw_text
        current_chapter: SOPChapterContent | None = None
        current_validation = prior_validation
        last_error = prior_parse_error

        base_sys, base_user, evidence_ids = build_generation_prompts(
            spec, bundle, canonical_emergency_rule, self.config
        )

        attempts = 0
        for attempt in range(1, self.config.max_repair_attempts + 1):
            attempts = attempt
            diag_summary = (
                json.dumps([d.model_dump() for d in current_validation.diagnostics], indent=2)
                if current_validation
                else prior_parse_error
            )
            repair_user = (
                f"{base_user}\n\n"
                "TARGETED REPAIR INSTRUCTIONS:\n"
                f"Repair Attempt: {attempt}/{self.config.max_repair_attempts}\n"
                f"Diagnostics to fix:\n{diag_summary}\n\n"
                f"Previous output snippet:\n{current_raw[:1200]}\n\n"
                "Fix ONLY the failing/truncated/placeholder/ungrounded fields and return complete valid JSON."
            )
            budget = compute_token_budget(
                base_sys + "\n" + repair_user,
                context_window=self.config.context_window_tokens,
                safety_cushion=self.config.safety_cushion_tokens,
            )
            resp = self.provider.complete_json(
                chapter_id=spec.chapter_id,
                stage="repair",
                system_prompt=base_sys,
                user_prompt=repair_user,
                max_tokens=budget.max_output_tokens,
                evidence_ids=evidence_ids,
            )
            current_raw = resp.raw_text
            parsed, truncated, parse_err = parse_chapter_json(resp.raw_text, resp.finish_reason)
            if parsed is None:
                last_error = parse_err or ("Truncated response" if truncated else "Parse error")
                continue

            current_chapter = parsed
            current_validation = self.validator.validate(parsed, spec.chapter_id, bundle, source_catalog)
            if current_validation.valid:
                return RepairOutcome(
                    chapter=current_chapter,
                    validation=current_validation,
                    repair_attempts=attempts,
                    raw_text=current_raw,
                    error_message="",
                )
            last_error = "; ".join(d.message for d in current_validation.diagnostics)

        return RepairOutcome(
            chapter=current_chapter,
            validation=current_validation,
            repair_attempts=attempts,
            raw_text=current_raw,
            error_message=last_error,
        )
