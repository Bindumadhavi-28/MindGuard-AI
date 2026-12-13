"""Authoritative source registry and static canonical CH-05 loader/verifier."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from sop_pipeline.models import (
    EvidenceChunk,
    ProcedureStep,
    SOPChapterContent,
    ValidationDiagnostic,
    ValidationResult,
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_semver(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in ver.split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


@dataclass
class StaticLoadResult:
    """Outcome of loading and verifying the canonical static source bundle."""

    valid: bool
    manifest_hash: str
    manifest_version: str
    chapter_content: SOPChapterContent | None
    validation_result: ValidationResult
    canonical_emergency_rule: str = ""
    raw_directory: dict | None = None


def load_static_canonical_chapter(
    kb_dir: Path,
    inject_fault: str | None = None,
) -> StaticLoadResult:
    """Load CH-05 from static JSON files and strictly verify checksums, version, and evidence."""
    static_dir = kb_dir / "static"
    manifest_path = static_dir / "manifest.json"
    diagnostics: list[ValidationDiagnostic] = []

    if not manifest_path.exists():
        diag = ValidationDiagnostic(
            code="STATIC_MANIFEST_MISSING",
            field_path="manifest.json",
            message="Static manifest.json is missing.",
        )
        return StaticLoadResult(
            valid=False,
            manifest_hash="",
            manifest_version="",
            chapter_content=None,
            validation_result=ValidationResult(valid=False, diagnostics=[diag]),
        )

    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_version = str(manifest.get("manifest_version", "0.0.0"))
    min_supported = str(manifest.get("min_supported_version", "2026.1.0"))

    if inject_fault == "static_source_conflict_or_stale":
        manifest_version = "2024.0.0"

    if _parse_semver(manifest_version) < _parse_semver(min_supported):
        diagnostics.append(
            ValidationDiagnostic(
                code="STATIC_VERSION_STALE",
                field_path="manifest.manifest_version",
                message=(
                    f"Static manifest version {manifest_version} is stale "
                    f"(minimum supported: {min_supported})."
                ),
            )
        )

    files_meta = manifest.get("files", {})
    for filename, meta in files_meta.items():
        fpath = static_dir / filename
        if not fpath.exists():
            diagnostics.append(
                ValidationDiagnostic(
                    code="STATIC_FILE_MISSING",
                    field_path=filename,
                    message=f"Static file {filename} missing.",
                )
            )
            continue
        actual_sha = sha256_file(fpath)
        expected_sha = meta.get("sha256", "")
        if actual_sha != expected_sha:
            diagnostics.append(
                ValidationDiagnostic(
                    code="STATIC_CHECKSUM_MISMATCH",
                    field_path=filename,
                    message=f"Checksum mismatch for {filename}: expected {expected_sha}, got {actual_sha}.",
                )
            )

    dir_path = static_dir / "canonical_statutory_directory.json"
    reg_path = static_dir / "synthetic_campus_registry.json"
    if not dir_path.exists() or not reg_path.exists():
        return StaticLoadResult(
            valid=False,
            manifest_hash=manifest_hash,
            manifest_version=manifest_version,
            chapter_content=None,
            validation_result=ValidationResult(valid=False, diagnostics=diagnostics),
        )

    directory = json.loads(dir_path.read_text(encoding="utf-8"))
    registry = json.loads(reg_path.read_text(encoding="utf-8"))

    if inject_fault == "static_missing_evidence":
        directory["required_evidence_ids"] = ["SRC-MHCA-2017-S115"]
        directory["statutory_provisions"] = [
            p for p in directory.get("statutory_provisions", []) if p.get("source_id") == "SRC-MHCA-2017-S115"
        ]

    required_ids = set(manifest.get("required_evidence_ids", []))
    present_ids = {
        *(p.get("source_id", "") for p in directory.get("statutory_provisions", [])),
        *(h.get("source_id", "") for h in directory.get("emergency_helplines", [])),
        *directory.get("required_evidence_ids", []),
    }
    missing_ids = sorted(required_ids - present_ids)
    if missing_ids:
        diagnostics.append(
            ValidationDiagnostic(
                code="STATIC_MISSING_EVIDENCE",
                field_path="CH-05.required_evidence_ids",
                message=f"Canonical static source missing required evidence IDs: {missing_ids}",
            )
        )

    if directory.get("version") != manifest_version and not diagnostics:
        diagnostics.append(
            ValidationDiagnostic(
                code="STATIC_VERSION_CONFLICT",
                field_path="CH-05.version",
                message=(
                    f"Directory version {directory.get('version')} conflicts with "
                    f"manifest version {manifest_version}."
                ),
            )
        )

    helpline_lines = [
        f"{h['service_name']}: {h['number']} ({h['availability']}) — {h['use_case']} [{h['source_id']}]"
        for h in directory.get("emergency_helplines", [])
    ]
    provision_steps = [
        ProcedureStep(
            step_number=idx + 1,
            actor_role="All Campus Responders & Wellness Officers",
            action=f"{p['statute']} ({p['section']}): {p['mandate']} (URL: {p['url']})",
            decision_trigger="Mandatory statutory reference during crisis escalation, transfer, or record handling",
            evidence_ids=[p["source_id"]],
        )
        for idx, p in enumerate(directory.get("statutory_provisions", []))
    ]
    if len(provision_steps) < 2:
        # Preserve schema constructability while keeping validation failure intact
        provision_steps.append(
            ProcedureStep(
                step_number=len(provision_steps) + 1,
                actor_role="Campus Security & Duty Warden",
                action="Verify helpline dispatch contacts: " + "; ".join(helpline_lines[:2]),
                decision_trigger="Immediate crisis contact lookup",
                evidence_ids=["SRC-TELEMANAS-14416"],
            )
        )

    campus_contacts = "; ".join(
        f"{c['role']}: {c['extension']} ({c['location']})" for c in registry.get("contacts", [])
    )

    chapter = SOPChapterContent(
        chapter_id="CH-05",
        title=directory["title"],
        objective=directory["objective"],
        scope_and_triggers=(
            "Applies across all campus, hostel, laboratory, and digital crisis workflows at "
            f"{registry['institution_name']}. Statutory helplines: {'; '.join(helpline_lines)}"
        ),
        primary_roles=[
            "24x7 Campus Medical & Ambulance Desk",
            "Duty Psychological Counsellor",
            "Chief Hostel Warden",
            "Campus Security Control Room",
        ],
        emergency_sequencing_rule=directory["canonical_emergency_sequencing_rule"],
        step_by_step_procedures=provision_steps,
        escalation_and_handoff=f"Synthetic Campus Contacts: {campus_contacts}",
        legal_and_privacy_controls=(
            "Static canonical directory verified via SHA-256 manifest. "
            "All listed provisions carry exact Mental Healthcare Act 2017 and UGC citations."
        ),
        evidence_citations=sorted(
            {
                *(p.get("source_id", "") for p in directory.get("statutory_provisions", [])),
                *(h.get("source_id", "") for h in directory.get("emergency_helplines", [])),
            }
            - {""}
        ),
        synthetic_verification_scenario=(
            "Synthetic verification drill: Duty Warden looks up CH-05, confirms Tele-MANAS 14416, "
            "112 ERSS, and UGC Anti-Ragging 1800-180-5522 match manifest checksum before campus posting."
        ),
    )

    valid = len(diagnostics) == 0
    return StaticLoadResult(
        valid=valid,
        manifest_hash=manifest_hash,
        manifest_version=manifest_version,
        chapter_content=chapter,
        validation_result=ValidationResult(
            valid=valid,
            diagnostics=diagnostics,
            missing_citations=missing_ids,
        ),
        canonical_emergency_rule=directory.get("canonical_emergency_sequencing_rule", ""),
        raw_directory=directory,
    )


def build_source_catalog(chunks: list[EvidenceChunk]) -> dict[str, EvidenceChunk]:
    """Map chunk_id -> EvidenceChunk for fast authoritative provenance lookup."""
    return {chunk.chunk_id: chunk for chunk in chunks}
