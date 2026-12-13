"""DeterministicValidator: pure-Python schema, placeholder, citation, and PII checks."""

from __future__ import annotations

import re

from sop_pipeline.models import (
    EvidenceChunk,
    RetrievalBundle,
    SOPChapterContent,
    ValidationDiagnostic,
    ValidationResult,
)

PLACEHOLDER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bTBD\b", re.I),
    re.compile(r"\bTBD_[A-Z0-9_]+\b", re.I),
    re.compile(r"\bTODO\b", re.I),
    re.compile(r"\bXXX+\b"),
    re.compile(r"\[INSERT[^\]]*\]", re.I),
    re.compile(r"\{\{[^}]+\}\}"),
    re.compile(r"<PLACEHOLDER[^>]*>", re.I),
)

# Synthetic-safe patterns: allow @ait-campus.example.edu and approved helpline/synthetic numbers
PERSONAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail)\.com\b", re.I)
AADHAAR_LIKE_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")


def _walk_strings(obj: object, prefix: str = "") -> list[tuple[str, str]]:
    """Collect (field_path, string_value) pairs recursively."""
    pairs: list[tuple[str, str]] = []
    if isinstance(obj, str):
        pairs.append((prefix, obj))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            pairs.extend(_walk_strings(item, f"{prefix}[{idx}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            next_prefix = f"{prefix}.{k}" if prefix else str(k)
            pairs.extend(_walk_strings(v, next_prefix))
    return pairs


class DeterministicValidator:
    """Zero-LLM deterministic validator enforcing hard structural & grounding rules."""

    def validate(
        self,
        chapter: SOPChapterContent,
        expected_chapter_id: str,
        bundle: RetrievalBundle | None,
        source_catalog: dict[str, EvidenceChunk],
    ) -> ValidationResult:
        diagnostics: list[ValidationDiagnostic] = []
        unresolved_placeholders: list[str] = []
        missing_citations: list[str] = []
        pii_hits: list[str] = []

        if chapter.chapter_id != expected_chapter_id:
            diagnostics.append(
                ValidationDiagnostic(
                    code="CHAPTER_ID_MISMATCH",
                    field_path="chapter_id",
                    message=f"Expected {expected_chapter_id}, got {chapter.chapter_id}.",
                )
            )

        data = chapter.model_dump()
        for field_path, text in _walk_strings(data):
            for pat in PLACEHOLDER_PATTERNS:
                match = pat.search(text)
                if match:
                    token = match.group(0)
                    unresolved_placeholders.append(f"{field_path}: {token}")
                    diagnostics.append(
                        ValidationDiagnostic(
                            code="UNRESOLVED_PLACEHOLDER",
                            field_path=field_path,
                            message=f"Unresolved placeholder '{token}' detected in {field_path}.",
                        )
                    )
            for pii_pat, label in (
                (PERSONAL_EMAIL_RE, "personal_email"),
                (AADHAAR_LIKE_RE, "aadhaar_like_id"),
            ):
                if pii_pat.search(text):
                    pii_hits.append(f"{field_path}: {label}")
                    diagnostics.append(
                        ValidationDiagnostic(
                            code="PII_DETECTED",
                            field_path=field_path,
                            message=f"Potential real PII ({label}) detected in {field_path}.",
                        )
                    )

        # Evidence citation verification
        allowed_bundle_ids = {item.chunk.chunk_id for item in bundle.results} if bundle else set(source_catalog)
        all_cited = set(chapter.evidence_citations)
        for step in chapter.step_by_step_procedures:
            all_cited.update(step.evidence_ids)

        for cid in sorted(all_cited):
            chunk = source_catalog.get(cid)
            if chunk is None or cid not in allowed_bundle_ids:
                missing_citations.append(cid)
                diagnostics.append(
                    ValidationDiagnostic(
                        code="UNSUPPORTED_CITATION",
                        field_path="evidence_citations",
                        message=f"Citation '{cid}' is missing from verified active retrieval evidence.",
                    )
                )
            elif chunk.status.lower() != "active":
                missing_citations.append(cid)
                diagnostics.append(
                    ValidationDiagnostic(
                        code="INACTIVE_CITATION",
                        field_path="evidence_citations",
                        message=f"Citation '{cid}' has non-active status '{chunk.status}'.",
                    )
                )

        return ValidationResult(
            valid=len(diagnostics) == 0,
            diagnostics=diagnostics,
            unresolved_placeholders=unresolved_placeholders,
            missing_citations=missing_citations,
            pii_hits=pii_hits,
        )
