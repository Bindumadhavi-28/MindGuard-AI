"""Agent 1: validate fictional intake and create the shared scenario assessment."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Any

from agents.scenario_assessment import ScenarioAssessment, assess_scenario

PERSONAL_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud)\.com\b", re.I
)
AADHAAR_LIKE_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
PHONE_10_RE = re.compile(r"(?<!\d)(\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
NAMED_ID_RE = re.compile(
    r"\b(student\s*name|patient\s*name|roll\s*(no|number)|usn|mrn|patient\s*id|reg(istration)?\s*no)\s*[:=]\s*[A-Za-z0-9]",
    re.I,
)


def generate_scenario_id() -> str:
    """Create a date-prefixed ID with enough random bits for low collision risk."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    suffix = uuid.uuid4().hex[:12].upper()
    return f"SCEN-{stamp}-{suffix}"


def detect_personal_data(text: str) -> list[str]:
    """Check selected common personal identifier formats in fictional-only input."""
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


def _legacy_domain_label(assessment: ScenarioAssessment) -> str:
    """Keep the former display labels while the shared model uses canonical domains."""
    if assessment.classification_uncertain:
        return "Uncertain / Needs Qualified Human Review"
    if assessment.primary_domain == "Financial Fraud":
        if any(
            evidence.kind == "institutional_impersonation"
            for evidence in assessment.supporting_evidence
        ):
            return "Financial Fraud / Payment Scam / Institutional Impersonation"
        return "Financial Integrity & Fee Payment Fraud"
    if assessment.primary_domain == "Digital Privacy":
        if "Student Safeguarding" in assessment.secondary_concerns:
            return "Digital Privacy Violation / Online Harassment"
        return "Digital Privacy & Data Protection"
    if assessment.primary_domain == "Cybersecurity":
        return "Digital Conduct & Cyber Safety"
    if assessment.primary_domain == "Academic Administration":
        return "Academic Advising & Institutional Support"
    if assessment.primary_domain == "Academic Stress & Student Wellbeing":
        return "Academic Stress & Student Wellbeing"
    if assessment.primary_domain == "Laboratory Safety":
        return "Laboratory Chemical Safety"
    if assessment.primary_domain == "Fire Safety":
        return "Fire Safety & Evacuation"
    if assessment.primary_domain == "Student Safeguarding":
        return "Safeguarding, Harassment & Anti-Bullying"
    if assessment.primary_domain == "Hostel and Facility Management":
        return "Institutional Operations & Student Grievance"
    return assessment.primary_domain


def _legacy_classification(assessment: ScenarioAssessment) -> dict[str, Any]:
    confidence = assessment.classification_confidence
    confidence_label = (
        "High" if confidence >= 0.8 else "Moderate" if confidence >= 0.6 else "Uncertain"
    )
    legacy_profile = {
        "digital_privacy": "cyber_digital_safety",
        "cybersecurity": "cyber_digital_safety",
        "student_safeguarding": "harassment_safeguarding",
        "academic_distress": "emotional_distress",
        "mental_wellness": "emotional_distress",
        "transportation_safety": "physical_safety_threat",
        "electrical_infrastructure": "physical_safety_threat",
        "medical_emergency": "physical_safety_threat",
        "academic_administration": "institutional_admin_support",
        "scholarship_financial_aid": "institutional_admin_support",
        "hostel_facility_management": "institutional_admin_support",
    }.get(assessment.domain_profile, assessment.domain_profile)
    return {
        "domain": _legacy_domain_label(assessment),
        "primary_domain": assessment.primary_domain,
        "incident_type": assessment.incident_type,
        "scenario_profile": legacy_profile,
        "confidence": f"{confidence_label} ({confidence:.2f})",
        "confidence_score": confidence,
        "uncertain": assessment.classification_uncertain,
        "is_mental_health_scenario": assessment.domain_profile
        in {"mental_wellness", "academic_distress", "suicidal_self_harm"},
        "secondary_concerns": [
            "Online Harassment / Cyberbullying"
            if item == "Student Safeguarding" and assessment.primary_domain == "Digital Privacy"
            else item
            for item in assessment.secondary_concerns
        ],
        "supporting_evidence": [item.model_dump() for item in assessment.supporting_evidence],
        "missing_information": assessment.missing_information,
    }


def classify_scenario_automatically(description: str) -> dict[str, Any]:
    """Compatibility facade over the shared classifier; no independent rules live here."""
    return _legacy_classification(assess_scenario(description.strip(), "SCEN-CLASSIFICATION"))


def extract_scenario_context(
    description: str,
    notes: str = "",
    scenario_id: str = "SCEN-CONTEXT",
) -> dict[str, Any]:
    """Project the shared assessment into the legacy context shape used by the UI."""
    assessment = assess_scenario(description.strip(), scenario_id)
    classification = _legacy_classification(assessment)
    settings = [assessment.primary_setting] if assessment.primary_setting else []
    return {
        "settings": settings,
        "primary_setting": assessment.primary_setting or "Setting not specified",
        "setting_supported_by_description": assessment.primary_setting is not None,
        "affected_people": assessment.affected_people,
        "mentioned_roles": assessment.relevant_roles,
        "auto_classification": classification,
        "assessment": assessment.model_dump(mode="json"),
        "supporting_notes": " ".join(notes.split()),
        "notes_roles": [],
        "temporal_cues": [],
        "documentation_gap_noted": False,
        "summary": assessment.scenario_summary,
    }


def run_intake_agent(
    *,
    scenario_description: str,
    category: str | None = None,
    notes: str = "",
    scenario_id: str | None = None,
) -> dict[str, Any]:
    """Validate and normalize input, then create the authoritative typed assessment."""
    _ = category
    raw_description = (scenario_description or "").strip()
    raw_notes = (notes or "").strip()
    if len(raw_description) < 10:
        raise ValueError("Scenario description must be at least 10 characters long.")

    pii_hits = detect_personal_data(f"{raw_description} {raw_notes}")
    if pii_hits:
        raise ValueError(
            "Input blocked: detected "
            + ", ".join(pii_hits)
            + ". Do not enter real student, patient, or personal data — use synthetic scenarios only."
        )

    normalized_description = " ".join(raw_description.split())
    normalized_notes = " ".join(raw_notes.split())
    assigned_id = (scenario_id or "").strip() or generate_scenario_id()
    assessment = assess_scenario(normalized_description, assigned_id)
    context = extract_scenario_context(normalized_description, normalized_notes, assigned_id)
    context["assessment"] = assessment.model_dump(mode="json")
    context["auto_classification"] = _legacy_classification(assessment)
    category_label = _legacy_domain_label(assessment)

    return {
        "scenario_id": assigned_id,
        "category": category_label,
        "auto_domain": category_label,
        "primary_domain": assessment.primary_domain,
        "incident_type": assessment.incident_type,
        "classification_confidence": f"{assessment.classification_confidence:.2f}",
        "classification_uncertain": assessment.classification_uncertain,
        "is_mental_health_scenario": assessment.domain_profile
        in {"mental_wellness", "academic_distress", "suicidal_self_harm"},
        "normalized_description": normalized_description,
        "notes": normalized_notes,
        "combined_query": normalized_description,
        "context": context,
        "assessment": assessment.model_dump(mode="json"),
        "status": "Completed",
    }
