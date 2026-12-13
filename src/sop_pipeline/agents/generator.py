"""GeneratorAgent: produces structured SOPChapterContent grounded in RAG evidence."""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import ValidationError

from sop_pipeline.config import PROMPT_VERSION, SCHEMA_VERSION, ChapterSpec, PipelineConfig
from sop_pipeline.models import RetrievalBundle, SOPChapterContent
from sop_pipeline.providers.base import LLMProvider
from sop_pipeline.tokens import compute_token_budget, detect_truncation, fit_evidence_to_budget


@dataclass
class GenerationAttemptResult:
    """Result of one generation or repair call."""

    raw_text: str
    chapter: SOPChapterContent | None
    truncated: bool
    parse_error: str
    attempts: int


def build_generation_prompts(
    spec: ChapterSpec,
    bundle: RetrievalBundle,
    canonical_emergency_rule: str,
    config: PipelineConfig,
) -> tuple[str, str, list[str]]:
    """Build system and user prompts strictly within the context window budget."""
    system_prompt = (
        f"You are the SOP Generator Agent ({PROMPT_VERSION}, {SCHEMA_VERSION}) for Apex Institute of Technology (Synthetic).\n"
        "Generate a strictly grounded JSON object matching SOPChapterContent.\n"
        "RULES:\n"
        "1. Use ONLY synthetic campus names/extensions. Never include real student or patient data.\n"
        "2. Cite ONLY active [SRC-*] chunk IDs present in the provided Evidence Bundle.\n"
        "3. Preserve the canonical emergency sequencing rule verbatim in `emergency_sequencing_rule`.\n"
        "4. Leave ZERO placeholders (no TBD, TODO, XXX, [INSERT...], or {{...}}).\n"
        "5. Output ONLY valid JSON without markdown code fences."
    )

    schema_hint = json.dumps(
        {
            "chapter_id": spec.chapter_id,
            "title": spec.title,
            "objective": "string",
            "scope_and_triggers": "string",
            "primary_roles": ["string"],
            "emergency_sequencing_rule": canonical_emergency_rule,
            "step_by_step_procedures": [
                {
                    "step_number": 1,
                    "actor_role": "string",
                    "action": "string",
                    "decision_trigger": "string",
                    "evidence_ids": ["SRC-..."],
                }
            ],
            "escalation_and_handoff": "string",
            "legal_and_privacy_controls": "string",
            "evidence_citations": ["SRC-..."],
            "synthetic_verification_scenario": "string",
        }
    )

    base_user_prefix = (
        f"Chapter ID: {spec.chapter_id}\n"
        f"Title: {spec.title}\n"
        f"Objective: {spec.objective}\n"
        f"Canonical Emergency Sequencing Rule: {canonical_emergency_rule}\n"
        f"JSON Schema Skeleton: {schema_hint}\n\n"
        "Authoritative Evidence Bundle:\n"
    )
    from sop_pipeline.tokens import estimate_tokens

    base_tokens = estimate_tokens(system_prompt) + estimate_tokens(base_user_prefix)

    evidence_blocks: list[str] = []
    evidence_ids: list[str] = []
    for item in bundle.results:
        c = item.chunk
        evidence_ids.append(c.chunk_id)
        evidence_blocks.append(
            f"- [{c.chunk_id}] {c.title} ({c.provision}, {c.date}, jurisdiction={c.jurisdiction}, url={c.url}): "
            f"{item.sanitized_content}"
        )

    fitted_blocks = fit_evidence_to_budget(
        evidence_blocks,
        base_prompt_tokens=base_tokens,
        context_window=config.context_window_tokens,
        safety_cushion=config.safety_cushion_tokens,
    )
    user_prompt = base_user_prefix + "\n".join(fitted_blocks)
    return system_prompt, user_prompt, evidence_ids


def parse_chapter_json(raw_text: str, finish_reason: str | None = None) -> tuple[SOPChapterContent | None, bool, str]:
    """Parse raw model output into SOPChapterContent, detecting truncation or schema errors."""
    truncated = detect_truncation(raw_text, finish_reason)
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").lstrip("json").strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, truncated, f"JSON decode failed: {exc}"

    try:
        chapter = SOPChapterContent.model_validate(payload)
        return chapter, truncated, ""
    except ValidationError as exc:
        return None, truncated, f"Schema validation failed: {exc.errors()[0]['msg']}"


class GeneratorAgent:
    """Invokes the configured LLMProvider to draft a single SOP chapter."""

    def __init__(self, provider: LLMProvider, config: PipelineConfig) -> None:
        self.provider = provider
        self.config = config

    def generate(
        self,
        spec: ChapterSpec,
        bundle: RetrievalBundle,
        canonical_emergency_rule: str,
    ) -> GenerationAttemptResult:
        system_prompt, user_prompt, evidence_ids = build_generation_prompts(
            spec, bundle, canonical_emergency_rule, self.config
        )
        budget = compute_token_budget(
            system_prompt + "\n" + user_prompt,
            context_window=self.config.context_window_tokens,
            safety_cushion=self.config.safety_cushion_tokens,
        )
        if not budget.fits_context:
            return GenerationAttemptResult(
                raw_text="",
                chapter=None,
                truncated=True,
                parse_error="Prompt exceeded context window budget after evidence fitting.",
                attempts=0,
            )

        resp = self.provider.complete_json(
            chapter_id=spec.chapter_id,
            stage="generate",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            max_tokens=budget.max_output_tokens,
            evidence_ids=evidence_ids,
        )
        chapter, truncated, err = parse_chapter_json(resp.raw_text, resp.finish_reason)
        return GenerationAttemptResult(
            raw_text=resp.raw_text,
            chapter=chapter,
            truncated=truncated,
            parse_error=err,
            attempts=resp.attempts,
        )
