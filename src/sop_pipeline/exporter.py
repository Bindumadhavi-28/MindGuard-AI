"""Artifact exporter: generates Markdown SOP manual, audit report, and JSON bundle."""

from __future__ import annotations

from pathlib import Path

from sop_pipeline.checkpoint import atomic_write_text
from sop_pipeline.config import CHAPTER_SPECS
from sop_pipeline.models import EvidenceChunk, RunState


def export_run_artifacts(
    artifacts_dir: Path,
    state: RunState,
    source_catalog: dict[str, EvidenceChunk],
) -> None:
    """Export human-readable SOP manual, audit report, and JSON bundle."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(artifacts_dir / "sop_bundle.json", state.model_dump_json(indent=2))

    # Build SOP Manual Markdown
    sop_lines: list[str] = [
        "# Mental Wellness Crisis Response Standard Operating Procedure (SOP)",
        "**Institution:** Apex Institute of Technology (AIT) — Synthetic Engineering Campus",
        f"**Run ID:** `{state.run_id}` | **Provider:** `{state.provider}` (`{state.model}`)",
        f"**Publication Status:** `{state.publication_status.value}` | **Aggregate Score:** `{state.aggregate_score}/100`",
        "",
        "> **Synthetic Data Notice:** All campus entities, contacts, and verification scenarios are strictly synthetic.",
        "",
    ]
    for spec in CHAPTER_SPECS:
        cp = state.chapters.get(spec.chapter_id)
        sop_lines.append(f"## {spec.chapter_id}: {spec.title}")
        if cp is None or cp.chapter_content is None:
            sop_lines.append(
                f"- **Status:** `{cp.lifecycle_state.value if cp else 'Missing'}` | "
                f"**Audit:** `{cp.audit_verdict.value if cp else 'Not run'}`"
            )
            if cp and cp.error_message:
                sop_lines.append(f"- **Failure Reason:** {cp.error_message}")
            sop_lines.append("")
            continue

        ch = cp.chapter_content
        sop_lines.extend(
            [
                f"- **Lifecycle:** `{cp.lifecycle_state.value}` | **Audit Verdict:** `{cp.audit_verdict.value}`",
                f"- **Objective:** {ch.objective}",
                f"- **Scope & Triggers:** {ch.scope_and_triggers}",
                f"- **Primary Roles:** {', '.join(ch.primary_roles)}",
                f"- **Emergency Sequencing Rule:** `{ch.emergency_sequencing_rule}`",
                "",
                "### Step-by-Step Procedures",
            ]
        )
        for step in ch.step_by_step_procedures:
            sop_lines.append(
                f"{step.step_number}. **{step.actor_role}**: {step.action} "
                f"*(Trigger: {step.decision_trigger}; Evidence: {', '.join(step.evidence_ids)})*"
            )
        sop_lines.extend(
            [
                "",
                f"- **Escalation & Handoff:** {ch.escalation_and_handoff}",
                f"- **Legal & Privacy Controls:** {ch.legal_and_privacy_controls}",
                f"- **Synthetic Verification Scenario:** {ch.synthetic_verification_scenario}",
                f"- **Citations:** {', '.join(ch.evidence_citations)}",
                "",
            ]
        )

    # Authoritative Bibliography
    sop_lines.append("## Authoritative Sources Referenced")
    cited_all: set[str] = set()
    for cp in state.chapters.values():
        if cp.chapter_content:
            cited_all.update(cp.chapter_content.evidence_citations)
    for cid in sorted(cited_all):
        src = source_catalog.get(cid)
        if src:
            sop_lines.append(
                f"- **{src.chunk_id}**: {src.title} — *{src.provision}* ({src.publisher}, {src.date}) — {src.url}"
            )

    atomic_write_text(artifacts_dir / "sop_manual.md", "\n".join(sop_lines))

    # Build Audit Report Markdown
    audit_lines: list[str] = [
        f"# SOP Pipeline Audit Report (`{state.run_id}`)",
        "",
        f"- **Publication Status:** `{state.publication_status.value}`",
        f"- **Aggregate Score (across 7 chapters):** `{state.aggregate_score}/100`",
        "- **Gate Summary:**",
        *[f"  - {r}" for r in state.publication_reasons],
        "",
        "| Chapter | State | Verdict | Score | Critical Gates |",
        "|---|---|---|---:|---|",
    ]
    for spec in CHAPTER_SPECS:
        cp = state.chapters.get(spec.chapter_id)
        if cp is None:
            audit_lines.append(f"| {spec.chapter_id} | Missing | Not run | 0.0 | CHAPTER_MISSING |")
            continue
        score = cp.audit_report.total_score if cp.audit_report else 0.0
        gates = "; ".join(cp.audit_report.critical_gate_failures) if cp.audit_report and cp.audit_report.critical_gate_failures else "None"
        audit_lines.append(
            f"| {spec.chapter_id} | {cp.lifecycle_state.value} | {cp.audit_verdict.value} | {score} | {gates} |"
        )
    atomic_write_text(artifacts_dir / "audit_report.md", "\n".join(audit_lines))
