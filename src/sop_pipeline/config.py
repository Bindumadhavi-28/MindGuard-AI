"""Configuration, chapter specifications, and rubric constants."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_KB_DIR = PROJECT_ROOT / "knowledge_base"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / os.getenv("SOP_OUTPUT_DIR", "runs")


@dataclass(frozen=True)
class ChapterSpec:
    """Declarative specification for one SOP chapter."""

    chapter_id: str
    title: str
    kind: str  # "dynamic" | "static"
    objective: str
    depends_on: tuple[str, ...]
    corpora: tuple[str, ...]
    retrieval_query: str
    required_keywords: tuple[str, ...]


CHAPTER_SPECS: tuple[ChapterSpec, ...] = (
    ChapterSpec(
        chapter_id="CH-01",
        title="Governance, Scope, Legal Mandate & Crisis Triage Activation",
        kind="dynamic",
        objective=(
            "Define crisis severity tiers, institutional legal mandate under MHCA 2017 "
            "and UGC Uniform Policy, and the immutable Life-Safety First emergency sequencing rule."
        ),
        depends_on=(),
        corpora=("legal_regulatory", "public_health_guidance", "institutional_operational", "approved_templates"),
        retrieval_query="Mental Healthcare Act Section 115 Section 94 UGC uniform policy crisis triage emergency sequencing life-safety",
        required_keywords=("112", "life-safety", "MHCA"),
    ),
    ChapterSpec(
        chapter_id="CH-02",
        title="Immediate Campus Crisis Response & Psychological First Aid",
        kind="dynamic",
        objective=(
            "Provide actionable first-responder procedures across hostels, laboratories, and classrooms "
            "using WHO Psychological First Aid (Look, Listen, Link) and lethal-means restriction."
        ),
        depends_on=("CH-01",),
        corpora=("public_health_guidance", "institutional_operational", "legal_regulatory", "approved_templates"),
        retrieval_query="hostel laboratory classroom responder Psychological First Aid Look Listen Link lethal means restriction warden",
        required_keywords=("Look", "Listen", "Link"),
    ),
    ChapterSpec(
        chapter_id="CH-03",
        title="Clinical Escalation, Emergency Transfer & External Helpline Coordination",
        kind="dynamic",
        objective=(
            "Coordinate urgent ambulance transfer, MHCA 2017 Section 94 emergency care (72-hour cap), "
            "and 24x7 Tele-MANAS (14416) / DMHP clinical linkage while preserving CH-01 sequencing."
        ),
        depends_on=("CH-01", "CH-02"),
        corpora=("legal_regulatory", "public_health_guidance", "institutional_operational", "approved_templates"),
        retrieval_query="Section 94 emergency treatment 72 hours ambulance hospital transfer Tele-MANAS 14416 clinical escalation",
        required_keywords=("14416", "72", "Section 94"),
    ),
    ChapterSpec(
        chapter_id="CH-04",
        title="Confidentiality, Data Governance, Consent & Nominated Representative Protocol",
        kind="dynamic",
        objective=(
            "Enforce MHCA 2017 Section 23 confidentiality, narrow threat-to-life disclosure exceptions, "
            "nominated representative engagement, and strict separation from academic ERP records."
        ),
        depends_on=("CH-01",),
        corpora=("legal_regulatory", "institutional_operational", "approved_templates"),
        retrieval_query="Section 23 confidentiality nominated representative wellness vault segregation academic ERP consent",
        required_keywords=("Section 23", "confidentiality", "nominated representative"),
    ),
    ChapterSpec(
        chapter_id="CH-05",
        title="Mandatory Statutory Helplines, Legal Provisions & Verified Emergency Directory",
        kind="static",
        objective=(
            "Deliver immutable, checksum-verified statutory helplines (112, Tele-MANAS 14416, Anti-Ragging 1800-180-5522) "
            "and Mental Healthcare Act 2017 legal citations."
        ),
        depends_on=(),
        corpora=("legal_regulatory", "public_health_guidance"),
        retrieval_query="static canonical statutory directory helplines 112 14416 Mental Healthcare Act 2017",
        required_keywords=("112", "14416", "1800-180-5522"),
    ),
    ChapterSpec(
        chapter_id="CH-06",
        title="Post-Crisis Academic Accommodation, Re-integration & Follow-up Care",
        kind="dynamic",
        objective=(
            "Establish non-discriminatory academic accommodation (MHCA Section 21), exam deferral, "
            "and structured 24h/72h/7d/30d Wellness Cell follow-up."
        ),
        depends_on=("CH-03", "CH-04", "CH-05"),
        corpora=("legal_regulatory", "public_health_guidance", "institutional_operational", "approved_templates"),
        retrieval_query="Section 21 non-discrimination return to campus accommodation 24 hours 72 hours 7 days 30 days follow-up",
        required_keywords=("Section 21", "follow-up"),
    ),
    ChapterSpec(
        chapter_id="CH-07",
        title="Gatekeeper Training, Preventive Audits, Drills & Postvention Protocol",
        kind="dynamic",
        objective=(
            "Operationalize UMMEED/NSPS gatekeeper training, semester tabletop drills, "
            "and WHO LIVE LIFE safe-messaging postvention protocols."
        ),
        depends_on=("CH-01", "CH-02", "CH-05"),
        corpora=("public_health_guidance", "legal_regulatory", "institutional_operational", "approved_templates"),
        retrieval_query="UMMEED gatekeeper training LIVE LIFE safe messaging semester drill postvention NSPS",
        required_keywords=("UMMEED", "gatekeeper"),
    ),
)

CHAPTER_SPEC_MAP: dict[str, ChapterSpec] = {c.chapter_id: c for c in CHAPTER_SPECS}

RUBRIC_WEIGHTS: dict[str, int] = {
    "structural_completeness": 20,
    "evidence_grounding": 25,
    "operational_actionability": 20,
    "legal_ethical_compliance": 20,
    "cross_chapter_coherence": 15,
}

PROMPT_VERSION = "sop-prompt-v1.0.0"
SCHEMA_VERSION = "sop-schema-v1.0.0"
AUDIT_RUBRIC_VERSION = "sop-rubric-v1.0.0"


@dataclass
class PipelineConfig:
    """Runtime configuration for pipeline execution."""

    provider: str = os.getenv("SOP_PROVIDER", "mock")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    timeout_seconds: float = float(os.getenv("GROQ_TIMEOUT_SECONDS", "30"))
    max_provider_retries: int = int(os.getenv("GROQ_MAX_RETRIES", "2"))
    max_repair_attempts: int = int(os.getenv("SOP_MAX_REPAIR_ATTEMPTS", "2"))
    context_window_tokens: int = int(os.getenv("SOP_CONTEXT_WINDOW_TOKENS", "8192"))
    safety_cushion_tokens: int = int(os.getenv("SOP_SAFETY_CUSHION_TOKENS", "512"))
    rag_min_score: float = float(os.getenv("SOP_RAG_MIN_SCORE", "0.18"))
    rag_top_k: int = int(os.getenv("SOP_RAG_TOP_K", "5"))
    rag_min_active_sources: int = 2
    kb_dir: Path = DEFAULT_KB_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    strict_publication_threshold: float = 80.0
    injected_faults: dict[str, str] = field(default_factory=dict)
