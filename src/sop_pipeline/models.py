"""Pydantic data models for chapters, RAG evidence, validation, audit, and checkpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class ChapterLifecycleState(str, Enum):
    NOT_STARTED = "Not started"
    NOT_GENERATED = "Not generated"
    GENERATED = "Generated"
    ACCEPTED = "Accepted"
    STATIC = "Static"


class AuditVerdict(str, Enum):
    NOT_RUN = "Not run"
    PASS = "Pass"
    FAIL = "Fail"


class PublicationStatus(str, Enum):
    PUBLISHED = "PUBLISHED"
    BLOCKED_AUDIT_FAIL = "BLOCKED_AUDIT_FAIL"
    BLOCKED_STATIC_ERROR = "BLOCKED_STATIC_ERROR"
    PARTIAL_INCOMPLETE = "PARTIAL_INCOMPLETE"
    GENERATION_ONLY = "GENERATION_ONLY"


class EvidenceChunk(BaseModel):
    """A single authoritative knowledge-base chunk."""

    chunk_id: str
    corpus: str
    title: str
    publisher: str
    date: str
    provision: str
    url: str
    jurisdiction: str
    authority_tier: int
    status: str
    version: str
    chapters: list[str] = Field(default_factory=list)
    content: str


class RetrievedEvidence(BaseModel):
    """Scored and sanitized evidence chunk returned by the RAG retriever."""

    chunk: EvidenceChunk
    bm25_score: float
    vector_score: float
    authority_score: float
    combined_score: float
    injection_flagged: bool = False
    sanitized_content: str


class RetrievalBundle(BaseModel):
    """Output of RetrieverAgent for a specific chapter."""

    chapter_id: str
    query: str
    status: str  # "OK" | "ABSTAIN_INSUFFICIENT_EVIDENCE"
    reason: str = ""
    results: list[RetrievedEvidence] = Field(default_factory=list)
    filtered_out_reasons: list[str] = Field(default_factory=list)
    injection_warnings: list[str] = Field(default_factory=list)


class ProcedureStep(BaseModel):
    """One numbered operational procedure step."""

    step_number: int = Field(..., ge=1)
    actor_role: str = Field(..., min_length=2)
    action: str = Field(..., min_length=10)
    decision_trigger: str = Field(..., min_length=3)
    evidence_ids: list[str] = Field(..., min_length=1)


class SOPChapterContent(BaseModel):
    """Strict structured content required for every SOP chapter."""

    chapter_id: str
    title: str
    objective: str = Field(..., min_length=15)
    scope_and_triggers: str = Field(..., min_length=15)
    primary_roles: list[str] = Field(..., min_length=1)
    emergency_sequencing_rule: str = Field(..., min_length=10)
    step_by_step_procedures: list[ProcedureStep] = Field(..., min_length=2)
    escalation_and_handoff: str = Field(..., min_length=15)
    legal_and_privacy_controls: str = Field(..., min_length=15)
    evidence_citations: list[str] = Field(..., min_length=1)
    synthetic_verification_scenario: str = Field(..., min_length=15)


class ValidationDiagnostic(BaseModel):
    """Field-level validation issue produced by DeterministicValidator."""

    code: str
    field_path: str
    message: str
    severity: str = "ERROR"  # "ERROR" | "WARNING"


class ValidationResult(BaseModel):
    """Result of deterministic validation on a draft or static chapter."""

    valid: bool
    diagnostics: list[ValidationDiagnostic] = Field(default_factory=list)
    unresolved_placeholders: list[str] = Field(default_factory=list)
    missing_citations: list[str] = Field(default_factory=list)
    pii_hits: list[str] = Field(default_factory=list)


class ParameterScore(BaseModel):
    """Score for a single rubric dimension."""

    parameter: str
    max_points: int
    awarded_points: float
    rationale: str


class AuditReport(BaseModel):
    """Detailed audit report for a single chapter."""

    chapter_id: str
    verdict: AuditVerdict
    total_score: float
    parameter_scores: list[ParameterScore] = Field(default_factory=list)
    critical_gate_failures: list[str] = Field(default_factory=list)
    cross_chapter_issues: list[str] = Field(default_factory=list)
    audited_at: str = Field(default_factory=utc_now_iso)


class ChapterCheckpoint(BaseModel):
    """Persistent checkpoint record for one chapter."""

    chapter_id: str
    lifecycle_state: ChapterLifecycleState = ChapterLifecycleState.NOT_STARTED
    audit_verdict: AuditVerdict = AuditVerdict.NOT_RUN
    input_hash: str = ""
    prompt_version: str = ""
    schema_version: str = ""
    static_manifest_hash: str = ""
    rag_corpus_hash: str = ""
    repair_attempts: int = 0
    provider_attempts: int = 0
    error_message: str = ""
    failure_stage: str = ""
    retrieval_bundle: RetrievalBundle | None = None
    chapter_content: SOPChapterContent | None = None
    validation_result: ValidationResult | None = None
    audit_report: AuditReport | None = None
    updated_at: str = Field(default_factory=utc_now_iso)


class RunState(BaseModel):
    """Top-level pipeline run state persisted atomically for resume and reporting."""

    run_id: str
    mode: str
    provider: str
    model: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    publication_status: PublicationStatus = PublicationStatus.PARTIAL_INCOMPLETE
    publication_reasons: list[str] = Field(default_factory=list)
    aggregate_score: float = 0.0
    chapters: dict[str, ChapterCheckpoint] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
