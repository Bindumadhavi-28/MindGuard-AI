"""Agent 1: Intake Agent — validates input, blocks real personal data, generates Scenario ID."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

PERSONAL_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud)\.com\b", re.I)
AADHAAR_LIKE_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PHONE_10_RE = re.compile(r"(?<!\d)(\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
NAMED_ID_RE = re.compile(
    r"\b(student\s*name|patient\s*name|roll\s*(no|number)|usn|mrn|patient\s*id|reg(istration)?\s*no)\s*[:=]\s*[A-Za-z0-9]",
    re.I,
)


def generate_scenario_id() -> str:
    """Create a deterministic-format unique Scenario ID."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:4].upper()
    return f"SCEN-{stamp}-{suffix}"


def detect_personal_data(text: str) -> list[str]:
    """Check for real student, patient, or personal identifiers (synthetic data only)."""
    issues: list[str] = []
    if PERSONAL_EMAIL_RE.search(text):
        issues.append("personal email address")
    if PHONE_10_RE.search(text):
        issues.append("10-digit personal phone number")
    if AADHAAR_LIKE_RE.search(text):
        issues.append("12-digit personal ID number")
    if NAMED_ID_RE.search(text):
        issues.append("explicit student/patient name or roll/MRN identifier")
    return issues


def run_intake_agent(
    *,
    scenario_description: str,
    category: str = "Emotional Distress",
    notes: str = "",
    scenario_id: str | None = None,
) -> dict[str, Any]:
    """Validate, sanitize, and normalize a fictional scenario for downstream agents."""
    raw_desc = (scenario_description or "").strip()
    raw_notes = (notes or "").strip()

    if len(raw_desc) < 10:
        raise ValueError("Scenario description must be at least 10 characters long.")

    pii_hits = detect_personal_data(f"{raw_desc} {raw_notes}")
    if pii_hits:
        raise ValueError(
            "Input blocked: detected "
            + ", ".join(pii_hits)
            + ". Do not enter real student, patient, or personal data — use synthetic scenarios only."
        )

    normalized_desc = " ".join(raw_desc.split())
    normalized_notes = " ".join(raw_notes.split())
    assigned_id = (scenario_id or "").strip() or generate_scenario_id()

    return {
        "scenario_id": assigned_id,
        "category": (category or "General Support").strip(),
        "normalized_description": normalized_desc,
        "notes": normalized_notes,
        "combined_query": f"{category} {normalized_desc} {normalized_notes}".strip(),
        "status": "Completed",
    }
