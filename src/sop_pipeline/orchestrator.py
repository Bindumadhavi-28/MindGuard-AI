"""Deterministic Pipeline Orchestrator: DAG execution, fault isolation, resume, and publication gate."""

from __future__ import annotations

import uuid

from sop_pipeline.agents.auditor import AuditorAgent, is_chapter_auditable
from sop_pipeline.agents.generator import GeneratorAgent
from sop_pipeline.agents.repair import RepairAgent
from sop_pipeline.agents.validator import DeterministicValidator
from sop_pipeline.checkpoint import (
    CheckpointStore,
    compute_chapter_input_hash,
    is_checkpoint_fresh,
)
from sop_pipeline.config import (
    CHAPTER_SPEC_MAP,
    CHAPTER_SPECS,
    PROMPT_VERSION,
    SCHEMA_VERSION,
    ChapterSpec,
    PipelineConfig,
)
from sop_pipeline.exporter import export_run_artifacts
from sop_pipeline.models import (
    AuditVerdict,
    ChapterCheckpoint,
    ChapterLifecycleState,
    EvidenceChunk,
    PublicationStatus,
    RunState,
    utc_now_iso,
)
from sop_pipeline.providers import GroqProvider, LLMProvider, MockProvider, RetryExhaustedError
from sop_pipeline.rag.index import load_corpora
from sop_pipeline.rag.retriever import HybridRetriever
from sop_pipeline.sources import build_source_catalog, load_static_canonical_chapter


def create_provider(config: PipelineConfig) -> LLMProvider:
    """Instantiate the configured LLM provider."""
    if config.provider == "mock":
        return MockProvider(
            injected_faults=config.injected_faults,
            max_retries=config.max_provider_retries,
        )
    if config.provider == "groq":
        return GroqProvider(
            api_key=config.groq_api_key,
            model=config.groq_model,
            timeout_seconds=config.timeout_seconds,
            max_retries=config.max_provider_retries,
        )
    raise ValueError(f"Unsupported provider '{config.provider}'. Use 'mock' or 'groq'.")


class PipelineOrchestrator:
    """Runs generate, audit, resume, and targeted repair workflows with strict isolation."""

    def __init__(
        self,
        config: PipelineConfig,
        provider: LLMProvider | None = None,
        extra_chunks: list[EvidenceChunk] | None = None,
    ) -> None:
        self.config = config
        self.provider = provider or create_provider(config)
        self.extra_chunks = extra_chunks
        self.validator = DeterministicValidator()
        self.generator = GeneratorAgent(self.provider, config)
        self.repair_agent = RepairAgent(self.provider, self.validator, config)
        self.auditor = AuditorAgent()

    def _select_specs(self, chapter_ids: list[str] | None) -> list[ChapterSpec]:
        if not chapter_ids:
            return list(CHAPTER_SPECS)
        requested = set(chapter_ids)
        unknown = requested - set(CHAPTER_SPEC_MAP)
        if unknown:
            raise ValueError(f"Unknown chapter ID(s): {sorted(unknown)}")
        return [spec for spec in CHAPTER_SPECS if spec.chapter_id in requested]

    def _run_static_chapter(
        self,
        spec: ChapterSpec,
        static_res,
        input_hash: str,
    ) -> ChapterCheckpoint:
        cp = ChapterCheckpoint(
            chapter_id=spec.chapter_id,
            lifecycle_state=ChapterLifecycleState.STATIC,
            audit_verdict=AuditVerdict.NOT_RUN,
            input_hash=input_hash,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            static_manifest_hash=static_res.manifest_hash,
            chapter_content=static_res.chapter_content,
            validation_result=static_res.validation_result,
            updated_at=utc_now_iso(),
        )
        if not static_res.valid:
            cp.failure_stage = "static_validation"
            cp.error_message = "; ".join(d.message for d in static_res.validation_result.diagnostics)
        return cp

    def _run_dynamic_chapter(
        self,
        spec: ChapterSpec,
        retriever: HybridRetriever,
        source_catalog: dict[str, EvidenceChunk],
        canonical_rule: str,
        static_manifest_hash: str,
        rag_corpus_hash: str,
        input_hash: str,
    ) -> ChapterCheckpoint:
        cp = ChapterCheckpoint(
            chapter_id=spec.chapter_id,
            input_hash=input_hash,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            static_manifest_hash=static_manifest_hash,
            rag_corpus_hash=rag_corpus_hash,
        )

        fault = self.config.injected_faults.get(spec.chapter_id) or self.config.injected_faults.get("*")
        bundle = retriever.retrieve(spec, top_k=self.config.rag_top_k, inject_fault=fault)
        cp.retrieval_bundle = bundle

        if bundle.status != "OK":
            cp.lifecycle_state = ChapterLifecycleState.NOT_GENERATED
            cp.audit_verdict = AuditVerdict.NOT_RUN
            cp.failure_stage = "rag_retrieval"
            cp.error_message = f"RAG abstained: {bundle.reason}"
            cp.updated_at = utc_now_iso()
            return cp

        try:
            gen = self.generator.generate(spec, bundle, canonical_rule)
        except RetryExhaustedError as exc:
            cp.lifecycle_state = ChapterLifecycleState.NOT_GENERATED
            cp.audit_verdict = AuditVerdict.NOT_RUN
            cp.provider_attempts = self.config.max_provider_retries + 1
            cp.failure_stage = "provider_generation"
            cp.error_message = str(exc)
            cp.updated_at = utc_now_iso()
            return cp

        cp.provider_attempts = gen.attempts

        if gen.chapter is not None:
            val = self.validator.validate(gen.chapter, spec.chapter_id, bundle, source_catalog)
            if val.valid:
                cp.chapter_content = gen.chapter
                cp.validation_result = val
                cp.lifecycle_state = ChapterLifecycleState.ACCEPTED
                cp.updated_at = utc_now_iso()
                return cp
        else:
            val = None

        # Needs targeted repair
        try:
            rep = self.repair_agent.repair(
                spec=spec,
                bundle=bundle,
                canonical_emergency_rule=canonical_rule,
                source_catalog=source_catalog,
                prior_raw_text=gen.raw_text,
                prior_parse_error=gen.parse_error,
                prior_validation=val,
            )
        except RetryExhaustedError as exc:
            cp.lifecycle_state = ChapterLifecycleState.NOT_GENERATED
            cp.audit_verdict = AuditVerdict.NOT_RUN
            cp.failure_stage = "provider_repair"
            cp.error_message = str(exc)
            cp.updated_at = utc_now_iso()
            return cp

        cp.repair_attempts = rep.repair_attempts
        cp.validation_result = rep.validation
        if rep.chapter is not None:
            cp.chapter_content = rep.chapter
            # Structurally accepted draft (audit will enforce critical gates if validation failed!)
            cp.lifecycle_state = ChapterLifecycleState.ACCEPTED
            if rep.validation and not rep.validation.valid:
                cp.failure_stage = "validation_after_repair"
                cp.error_message = rep.error_message
        else:
            cp.lifecycle_state = ChapterLifecycleState.NOT_GENERATED
            cp.failure_stage = "parse_after_repair"
            cp.error_message = rep.error_message or "Malformed output remained unparseable after repair."
        cp.updated_at = utc_now_iso()
        return cp

    def _evaluate_publication_gate(self, state: RunState, mode: str) -> None:
        if mode == "generate":
            state.publication_status = PublicationStatus.GENERATION_ONLY
            state.publication_reasons = ["Generation-only mode executed; audit not run."]
            return

        reasons: list[str] = []
        has_not_generated = False
        has_static_error = False
        has_audit_fail = False
        scored_values: list[float] = []

        for spec in CHAPTER_SPECS:
            cp = state.chapters.get(spec.chapter_id)
            if cp is None or cp.lifecycle_state in {
                ChapterLifecycleState.NOT_STARTED,
                ChapterLifecycleState.NOT_GENERATED,
            }:
                has_not_generated = True
                reasons.append(f"{spec.chapter_id}: {ChapterLifecycleState.NOT_GENERATED.value} ({cp.error_message if cp else 'missing'})")
                continue

            if cp.audit_report and cp.audit_report.verdict != AuditVerdict.NOT_RUN:
                scored_values.append(cp.audit_report.total_score)

            if cp.lifecycle_state == ChapterLifecycleState.STATIC and cp.audit_verdict == AuditVerdict.FAIL:
                has_static_error = True
                reasons.append(f"{spec.chapter_id}: Static | Fail ({cp.error_message})")
            elif cp.audit_verdict == AuditVerdict.FAIL:
                has_audit_fail = True
                gates = cp.audit_report.critical_gate_failures if cp.audit_report else []
                reasons.append(f"{spec.chapter_id}: Accepted | Fail ({'; '.join(gates) or cp.error_message})")
            elif cp.audit_verdict == AuditVerdict.NOT_RUN:
                has_not_generated = True
                reasons.append(f"{spec.chapter_id}: Audit Not run")

        state.aggregate_score = round(sum(scored_values) / len(CHAPTER_SPECS), 2)

        if has_not_generated:
            state.publication_status = PublicationStatus.PARTIAL_INCOMPLETE
        elif has_static_error:
            state.publication_status = PublicationStatus.BLOCKED_STATIC_ERROR
        elif has_audit_fail:
            state.publication_status = PublicationStatus.BLOCKED_AUDIT_FAIL
        elif state.aggregate_score < self.config.strict_publication_threshold:
            state.publication_status = PublicationStatus.BLOCKED_AUDIT_FAIL
            reasons.append(
                f"Aggregate score {state.aggregate_score} below threshold {self.config.strict_publication_threshold}."
            )
        else:
            state.publication_status = PublicationStatus.PUBLISHED
            reasons = ["All 7 chapters accepted/static-verified, 0 critical gate failures, score >= threshold."]

        state.publication_reasons = reasons

    def execute(
        self,
        mode: str = "run",
        run_id: str | None = None,
        chapter_ids: list[str] | None = None,
        force_rerun: bool = False,
    ) -> RunState:
        """Execute `run` (generate+audit), `generate`, `audit`, `resume`, or `repair`."""
        resolved_run_id = run_id or f"run-{uuid.uuid4().hex[:8]}"
        store = CheckpointStore(self.config.output_dir, resolved_run_id)

        static_fault = self.config.injected_faults.get("CH-05")
        static_res = load_static_canonical_chapter(self.config.kb_dir, inject_fault=static_fault)
        chunks, rag_corpus_hash = load_corpora(self.config.kb_dir, extra_chunks=self.extra_chunks)
        source_catalog = build_source_catalog(chunks)
        retriever = HybridRetriever(
            chunks=chunks,
            min_score=self.config.rag_min_score,
            min_active_sources=self.config.rag_min_active_sources,
        )
        canonical_rule = (
            static_res.canonical_emergency_rule
            or "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance BEFORE administrative reporting."
        )

        if mode in {"audit", "resume", "repair"}:
            state = store.load_run_state()
            state.mode = mode
        else:
            state = RunState(
                run_id=resolved_run_id,
                mode=mode,
                provider=self.provider.name,
                model=self.provider.model,
            )

        target_specs = self._select_specs(chapter_ids)
        # If repairing CH-01, automatically expand audit scope to dependent chapters
        audit_target_ids = {s.chapter_id for s in target_specs}
        if mode == "repair" and chapter_ids:
            for spec in CHAPTER_SPECS:
                if any(dep in audit_target_ids for dep in spec.depends_on):
                    audit_target_ids.add(spec.chapter_id)

        # Stage 1: Generation / Static Load (skipped in audit-only mode)
        if mode != "audit":
            for spec in target_specs:
                expected_hash = compute_chapter_input_hash(
                    chapter_id=spec.chapter_id,
                    static_manifest_hash=static_res.manifest_hash,
                    rag_corpus_hash=rag_corpus_hash,
                )
                existing_cp = state.chapters.get(spec.chapter_id)

                if mode == "resume" and not force_rerun and existing_cp and is_checkpoint_fresh(existing_cp, expected_hash):
                    # Preserve fresh accepted/static checkpoint idempotently
                    continue

                if spec.kind == "static":
                    cp = self._run_static_chapter(spec, static_res, expected_hash)
                else:
                    cp = self._run_dynamic_chapter(
                        spec=spec,
                        retriever=retriever,
                        source_catalog=source_catalog,
                        canonical_rule=canonical_rule,
                        static_manifest_hash=static_res.manifest_hash,
                        rag_corpus_hash=rag_corpus_hash,
                        input_hash=expected_hash,
                    )
                state.chapters[spec.chapter_id] = cp
                state.updated_at = utc_now_iso()
                store.save_run_state(state)

        # Stage 2: Audit (skipped in generate-only mode)
        if mode != "generate":
            for spec in CHAPTER_SPECS:
                if chapter_ids and spec.chapter_id not in audit_target_ids:
                    continue
                cp = state.chapters.get(spec.chapter_id)
                if cp is None:
                    continue
                if mode == "resume" and not force_rerun and cp.audit_report is not None and cp.audit_verdict != AuditVerdict.NOT_RUN:
                    expected_hash = compute_chapter_input_hash(
                        chapter_id=spec.chapter_id,
                        static_manifest_hash=static_res.manifest_hash,
                        rag_corpus_hash=rag_corpus_hash,
                    )
                    if is_checkpoint_fresh(cp, expected_hash):
                        continue

                if is_chapter_auditable(cp):
                    report = self.auditor.audit_chapter(
                        spec=spec,
                        checkpoint=cp,
                        all_chapters=state.chapters,
                        source_catalog=source_catalog,
                        canonical_emergency_rule=canonical_rule,
                    )
                    cp.audit_report = report
                    cp.audit_verdict = report.verdict
                else:
                    cp.audit_verdict = AuditVerdict.NOT_RUN
                cp.updated_at = utc_now_iso()
                state.chapters[spec.chapter_id] = cp

        self._evaluate_publication_gate(state, mode)
        state.updated_at = utc_now_iso()
        store.save_run_state(state)
        export_run_artifacts(store.artifacts_dir, state, source_catalog)
        return state
