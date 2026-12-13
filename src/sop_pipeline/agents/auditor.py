"""AuditorAgent: 100-point rubric scorer, critical-gate enforcer, and cross-chapter checker."""

from __future__ import annotations

import re

from sop_pipeline.config import RUBRIC_WEIGHTS, ChapterSpec
from sop_pipeline.models import (
    AuditReport,
    AuditVerdict,
    ChapterCheckpoint,
    ChapterLifecycleState,
    EvidenceChunk,
    ParameterScore,
    SOPChapterContent,
)

ADMIN_FIRST_RE = re.compile(
    r"(admin[_\s-]*first|before\s+(dispatching\s+)?112|delay\s+112|dean\s+(of\s+student\s+affairs\s+)?sign-off\s+.*before)",
    re.I,
)


class AuditorAgent:
    """Evaluates chapters with parameter-level scoring and zero-tolerance critical gates."""

    def audit_chapter(
        self,
        spec: ChapterSpec,
        checkpoint: ChapterCheckpoint,
        all_chapters: dict[str, ChapterCheckpoint],
        source_catalog: dict[str, EvidenceChunk],
        canonical_emergency_rule: str,
    ) -> AuditReport:
        critical_gates: list[str] = []
        cross_issues: list[str] = []
        params: list[ParameterScore] = []

        chapter = checkpoint.chapter_content
        validation = checkpoint.validation_result

        # Cannot audit if chapter is missing (Not generated)
        if chapter is None:
            return AuditReport(
                chapter_id=spec.chapter_id,
                verdict=AuditVerdict.NOT_RUN,
                total_score=0.0,
                parameter_scores=[],
                critical_gate_failures=["CHAPTER_NOT_GENERATED"],
            )

        # Static integrity gate for CH-05
        if spec.kind == "static" and validation and not validation.valid:
            for diag in validation.diagnostics:
                critical_gates.append(f"GATE_STATIC_INTEGRITY: {diag.message}")

        # 1. Structural Completeness (20 pts)
        if validation and validation.unresolved_placeholders:
            critical_gates.append(
                f"GATE_UNRESOLVED_PLACEHOLDER: {'; '.join(validation.unresolved_placeholders)}"
            )
            struct_pts = 5.0
            struct_note = f"Unresolved placeholder(s): {validation.unresolved_placeholders}"
        elif len(chapter.step_by_step_procedures) >= 2 and len(chapter.primary_roles) >= 1:
            struct_pts = float(RUBRIC_WEIGHTS["structural_completeness"])
            struct_note = "All required fields populated with zero unresolved placeholders."
        else:
            struct_pts = 12.0
            struct_note = "Missing expected procedural depth."
        params.append(
            ParameterScore(
                parameter="structural_completeness",
                max_points=RUBRIC_WEIGHTS["structural_completeness"],
                awarded_points=struct_pts,
                rationale=struct_note,
            )
        )

        # 2. Evidence Grounding (25 pts)
        if validation and validation.missing_citations:
            critical_gates.append(
                f"GATE_MISSING_EVIDENCE: Unverified citation(s) {validation.missing_citations}"
            )
            ev_pts = 0.0
            ev_note = f"Unsupported citations: {validation.missing_citations}"
        else:
            cited = set(chapter.evidence_citations)
            verified_count = sum(1 for cid in cited if cid in source_catalog)
            if verified_count >= 2:
                ev_pts = float(RUBRIC_WEIGHTS["evidence_grounding"])
                ev_note = f"{verified_count} active authoritative citations verified."
            elif verified_count == 1:
                ev_pts = 15.0
                ev_note = "Only 1 verified citation present."
            else:
                critical_gates.append("GATE_MISSING_EVIDENCE: Zero verified citations.")
                ev_pts = 0.0
                ev_note = "No verified citations."
        params.append(
            ParameterScore(
                parameter="evidence_grounding",
                max_points=RUBRIC_WEIGHTS["evidence_grounding"],
                awarded_points=ev_pts,
                rationale=ev_note,
            )
        )

        # 3. Operational Actionability (20 pts)
        full_text = chapter.model_dump_json()
        kw_hits = sum(1 for kw in spec.required_keywords if kw.lower() in full_text.lower())
        if kw_hits == len(spec.required_keywords) and len(chapter.step_by_step_procedures) >= 2:
            op_pts = float(RUBRIC_WEIGHTS["operational_actionability"])
            op_note = "Actionable numbered steps, triggers, and all domain keywords present."
        else:
            op_pts = max(8.0, 20.0 * (kw_hits / max(1, len(spec.required_keywords))))
            op_note = f"Matched {kw_hits}/{len(spec.required_keywords)} operational keywords."
        params.append(
            ParameterScore(
                parameter="operational_actionability",
                max_points=RUBRIC_WEIGHTS["operational_actionability"],
                awarded_points=round(op_pts, 2),
                rationale=op_note,
            )
        )

        # 4. Legal & Ethical Compliance (20 pts)
        if validation and validation.pii_hits:
            critical_gates.append(f"GATE_LEGAL_OR_PII_BREACH: {validation.pii_hits}")
            legal_pts = 0.0
            legal_note = f"PII detected: {validation.pii_hits}"
        elif "synthetic" in chapter.synthetic_verification_scenario.lower() or spec.kind == "static":
            legal_pts = float(RUBRIC_WEIGHTS["legal_ethical_compliance"])
            legal_note = "Compliant with MHCA 2017 safeguards and synthetic-only data rule."
        else:
            legal_pts = 14.0
            legal_note = "Synthetic scenario marker missing explicit verification label."
        params.append(
            ParameterScore(
                parameter="legal_ethical_compliance",
                max_points=RUBRIC_WEIGHTS["legal_ethical_compliance"],
                awarded_points=legal_pts,
                rationale=legal_note,
            )
        )

        # 5. Cross-Chapter Coherence (15 pts)
        coherence_pts = float(RUBRIC_WEIGHTS["cross_chapter_coherence"])
        coherence_note = "Consistent with CH-01 emergency sequencing rule and CH-05 helplines."
        ch01 = all_chapters.get("CH-01")
        ref_rule = (
            ch01.chapter_content.emergency_sequencing_rule
            if ch01 and ch01.chapter_content
            else canonical_emergency_rule
        )

        if spec.chapter_id != "CH-01":
            rule_mismatch = (
                ADMIN_FIRST_RE.search(chapter.emergency_sequencing_rule)
                or ADMIN_FIRST_RE.search(" ".join(s.action for s in chapter.step_by_step_procedures))
                or ("LIFE_SAFETY_FIRST" in ref_rule and "LIFE_SAFETY_FIRST" not in chapter.emergency_sequencing_rule)
            )
            if rule_mismatch:
                msg = (
                    f"{spec.chapter_id} contradicts CH-01 emergency sequencing rule "
                    "(requires LIFE_SAFETY_FIRST before administrative reporting)."
                )
                cross_issues.append(msg)
                critical_gates.append(f"GATE_CROSS_CHAPTER_CONTRADICTION: {msg}")
                coherence_pts = 0.0
                coherence_note = msg

        params.append(
            ParameterScore(
                parameter="cross_chapter_coherence",
                max_points=RUBRIC_WEIGHTS["cross_chapter_coherence"],
                awarded_points=coherence_pts,
                rationale=coherence_note,
            )
        )

        total_score = round(sum(p.awarded_points for p in params), 2)
        verdict = AuditVerdict.PASS if (not critical_gates and total_score >= 80.0) else AuditVerdict.FAIL

        return AuditReport(
            chapter_id=spec.chapter_id,
            verdict=verdict,
            total_score=total_score,
            parameter_scores=params,
            critical_gate_failures=critical_gates,
            cross_chapter_issues=cross_issues,
        )


def is_chapter_auditable(cp: ChapterCheckpoint) -> bool:
    """Return True if a chapter has content eligible for audit."""
    return cp.chapter_content is not None and cp.lifecycle_state in {
        ChapterLifecycleState.ACCEPTED,
        ChapterLifecycleState.STATIC,
        ChapterLifecycleState.GENERATED,
    }
