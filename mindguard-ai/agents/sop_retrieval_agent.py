"""Agent 3: retrieve scenario-compatible SOP passages and report evidence gaps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agents.scenario_assessment import ScenarioAssessment
from services.retrieval_service import load_sop_documents, search_sop_documents


_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "general_support": (
        "academic stress", "academic support", "ragging", "hostel safety",
        "water contamination", "food safety", "mental wellness", "attendance correction",
        "examination grievance", "infrastructure safety", "discrimination",
        "lost property", "library management", "it helpdesk", "event safety",
        "laboratory equipment safety", "first-year juniors", "embarrassing activities",
        "internal marks calculation", "grade sheet", "staircase railing",
        "damaged and loose", "learning management system", "assignment deadlines",
    ),
    "financial_fraud_response": (
        "financial fraud", "payment scam", "fee payment fraud", "transaction receipt",
        "payment provider", "payment link", "financial impersonation", "fraud reporting",
    ),
    "digital_privacy": (
        "non-consensual", "private photographs", "private messages", "digital evidence",
        "online harassment", "cyberbullying", "content removal", "privacy incident",
        "unauthorized disclosure",
    ),
    "cybersecurity": (
        "unauthorized access", "account compromise", "cybersecurity incident",
        "information security", "phishing", "account security",
    ),
    "transportation_safety": (
        "transport safety", "driver safety", "vehicle operation", "passenger safety",
        "distracted driving",
    ),
    "laboratory_chemical_incident": (
        "chemical spill", "chemical exposure", "laboratory safety", "spill response",
        "safety data sheet", "hazardous material",
    ),
    "fire_safety_incident": (
        "fire safety", "fire alarm", "fire evacuation", "smoke evacuation",
    ),
    "electrical_infrastructure": (
        "electrical hazard", "exposed wiring", "electrical safety", "electric shock",
        "facilities maintenance",
    ),
    "medical_emergency": (
        "medical emergency response", "first aid", "emergency medical response",
    ),
    "student_safeguarding": (
        "harassment", "bullying", "safeguarding", "ragging", "protective separation",
    ),
    "scholarship_financial_aid": (
        "scholarship", "financial aid", "grant disbursement", "student funding",
    ),
    "academic_distress": (
        "academic stress", "academic pressure", "academic support", "academic advising",
        "faculty mentor", "study planning", "examination pressure", "student wellbeing",
        "counselling referral", "counseling referral", "sleep disruption",
        "supportive check-in", "student distress", "psychological first aid",
        "early identification",
    ),
    "mental_wellness": (
        "emotional distress", "mental wellness", "counseling", "psychological first aid",
        "self-harm", "suicidal intent",
    ),
    "academic_administration": (
        "academic administration", "course registration", "attendance correction",
        "registrar", "academic records",
    ),
    "hostel_facility_management": (
        "hostel maintenance", "residential facility", "dormitory maintenance",
        "hostel infrastructure",
    ),
}

_SOURCE_EVIDENCE_TERMS: dict[str, tuple[str, ...]] = {
    "general_support": (
        "academic stress", "ragging", "hostel safety", "water contamination",
        "food safety", "mental wellness", "attendance correction",
        "examination grievance", "infrastructure safety", "discrimination",
        "lost property", "library management", "it helpdesk", "event safety",
        "laboratory equipment safety", "first-year juniors", "embarrassing activities",
        "internal marks calculation", "grade sheet", "staircase railing",
        "damaged and loose", "learning management system", "assignment deadlines",
    ),
    "financial_fraud_response": (
        "payment fraud", "payment scam", "fraudulent payment", "transaction receipt",
        "financial impersonation", "fraud reporting",
    ),
    "digital_privacy": (
        "non-consensual", "private photographs", "private messages", "digital evidence",
        "online harassment", "cyberbullying", "content removal", "unauthorized disclosure",
    ),
    "cybersecurity": (
        "unauthorized access", "account compromise", "information security",
        "cybersecurity incident", "phishing",
    ),
    "transportation_safety": (
        "transport safety", "distracted driving", "driver safety", "passenger safety",
    ),
    "laboratory_chemical_incident": (
        "chemical spill", "chemical exposure", "laboratory safety", "safety data sheet",
    ),
    "fire_safety_incident": ("fire safety", "fire evacuation", "fire alarm"),
    "electrical_infrastructure": (
        "electrical hazard", "electrical safety", "exposed wiring", "electric shock",
    ),
    "medical_emergency": (
        "medical emergency response", "emergency medical response", "first aid",
    ),
    "student_safeguarding": (
        "harassment", "bullying", "safeguarding", "ragging", "anti-bullying",
    ),
    "scholarship_financial_aid": (
        "scholarship", "financial aid", "grant disbursement", "student funding",
    ),
    "academic_distress": (
        "academic stress", "academic support", "academic pressure", "faculty mentor",
        "academic advising", "study planning", "wellbeing support", "student distress",
        "sleep disruption", "psychological first aid", "early identification",
    ),
    "mental_wellness": (
        "emotional distress", "mental wellness", "self-harm", "suicidal intent",
        "suicidal thoughts", "immediate self-harm risk", "psychological first aid",
    ),
    "academic_administration": (
        "academic administration", "course registration", "attendance correction",
        "academic records",
    ),
    "hostel_facility_management": (
        "hostel maintenance", "residential facility", "dormitory maintenance",
    ),
}


def _is_domain_compatible(document: dict[str, Any], profile: str) -> bool:
    terms = _DOMAIN_TERMS.get(profile)
    if not terms:
        return False
    content = " ".join(
        str(document.get(field, ""))
        for field in ("title", "category", "section_reference", "text")
    ).lower()
    return any(term in content for term in terms)


def supports_assessed_domain(profile: str, section: dict[str, Any]) -> bool:
    """Require passage content to support the assessed domain, not only its document label."""
    evidence_terms = _SOURCE_EVIDENCE_TERMS.get(profile)
    if not evidence_terms:
        return False
    content = " ".join(
        str(section.get(field, ""))
        for field in ("title", "section_reference", "retrieved_text", "text")
    ).lower()
    return any(term in content for term in evidence_terms)


def _coverage_gap(assessment: ScenarioAssessment) -> str:
    missing_by_profile = {
        "financial_fraud_response": "approved institutional fee-payment fraud, Finance/Accounts verification, dispute and reporting procedures",
        "digital_privacy": "student privacy/confidentiality, non-consensual image handling, digital evidence, complaint and platform-removal procedures",
        "cybersecurity": "institutional account compromise, containment, evidence handling and notification procedures",
        "transportation_safety": "transport safety, distracted-driving reporting and passenger-protection procedures",
        "laboratory_chemical_incident": "chemical-specific safety data sheet, spill response, exposure first aid and laboratory escalation contacts",
        "fire_safety_incident": "verified fire alarm, evacuation route, assembly point and building emergency procedures",
        "electrical_infrastructure": "electrical hazard isolation, facilities response and electrical safety procedures",
        "medical_emergency": "institutional event medical response and trained responder handoff procedures",
        "student_safeguarding": "student harassment/safeguarding complaint, confidentiality and protective-support procedures",
        "scholarship_financial_aid": "scholarship disbursement tracking, escalation and applicant communication procedures",
        "academic_distress": "approved academic-support and non-clinical wellbeing referral procedures",
        "mental_wellness": "approved institutional wellbeing, confidentiality and qualified-support procedures",
        "academic_administration": "approved registrar, academic records and registration procedures",
        "hostel_facility_management": "approved hostel maintenance and facility-safety procedures",
    }
    coverage = missing_by_profile.get(assessment.domain_profile, assessment.primary_domain)
    return (
        f"No approved institutional SOP covering {coverage} was found. "
        "A qualified local policy owner must confirm the applicable procedure before operational use."
    )


def identify_missing_sop_information(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    source_references: list[dict[str, Any]],
) -> list[str]:
    """Report source authority and coverage gaps without presenting demo content as policy."""
    assessment = ScenarioAssessment.model_validate(intake_data["assessment"])
    gaps: list[str] = []
    approved = [
        ref for ref in source_references if ref.get("is_approved_institutional_sop") is True
    ]
    if not source_references:
        gaps.append(
            f"No relevant SOP passage was retrieved for {assessment.primary_domain}; "
            "do not infer local rules or contacts from unrelated sources."
        )
    if not approved:
        gaps.append(_coverage_gap(assessment))
    if source_references:
        demo_count = sum(
            ref.get("authority_status") == "Fictional Demonstration Sample"
            for ref in source_references
        )
        public_count = sum(
            ref.get("authority_status") == "Verified Public Reference"
            for ref in source_references
        )
        unverified_count = sum(
            ref.get("authority_status") == "Unverified Source"
            for ref in source_references
        )
        if demo_count:
            gaps.append(
                f"{demo_count} relevant source passage(s) are fictional demonstration samples, not approved policy."
            )
        if public_count:
            gaps.append(
                f"{public_count} source passage(s) are verified public references, not institutional SOPs."
            )
        if unverified_count:
            gaps.append(
                f"{unverified_count} source passage(s) are unverified and cannot substantiate institutional instructions."
            )
    if assessment.classification_uncertain:
        gaps.extend(assessment.uncertainty_reasons)
    if assessment.missing_information:
        gaps.extend(assessment.missing_information)
    if triage_data.get("human_review_required", True):
        gaps.append("Qualified human review and local policy confirmation are required.")
    return list(dict.fromkeys(gaps))


def run_sop_retrieval_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    kb_path: Path,
    extra_docs: list[dict[str, Any]] | None = None,
    top_k: int = 4,
) -> dict[str, Any]:
    """Filter by the shared domain, score passages, and require approved sources for grounding."""
    assessment = ScenarioAssessment.model_validate(intake_data.get("assessment", {}))
    if assessment.scenario_id != intake_data.get("scenario_id"):
        raise ValueError("SOP retrieval assessment ID does not match the intake Scenario ID.")

    documents = load_sop_documents(kb_path, extra_docs=extra_docs)
    profile = assessment.domain_profile
    candidate_docs = [
        doc for doc in documents if _is_domain_compatible(doc, profile)
    ]
    ranked_matches = search_sop_documents(
        query=str(intake_data.get("normalized_description", "")).strip(),
        documents=candidate_docs,
        top_k=top_k,
        min_score=0.04,
    )
    matches = [
        doc for doc in ranked_matches
        if supports_assessed_domain(profile, doc)
    ]

    source_references = [
        {
            "doc_id": doc.get("doc_id", "UNKNOWN"),
            "source_doc_id": doc.get("source_doc_id", doc.get("doc_id", "UNKNOWN")),
            "passage_id": doc.get("passage_id", ""),
            "title": doc.get("title", "Untitled Document"),
            "issuing_organization": doc.get("issuing_organization", "Unavailable"),
            "publication_date": doc.get("publication_date", "Unavailable"),
            "section_reference": doc.get("section_reference", "Unavailable"),
            "url": doc.get("url", "Unavailable / Unverified"),
            "verification_status": doc.get("verification_status", "Unverified"),
            "approval_status": doc.get("approval_status", "Not Approved"),
            "authority_status": doc.get("authority_status", "Unverified Source"),
            "domain_profile": profile,
            "is_approved_institutional_sop": bool(
                doc.get("is_approved_institutional_sop", False)
            ),
            "score": doc.get("score", 0.0),
            "retrieved_text": doc.get("text", ""),
        }
        for doc in matches
    ]
    approved_count = sum(
        ref["is_approved_institutional_sop"] for ref in source_references
    )
    missing_information = identify_missing_sop_information(
        intake_data=intake_data,
        triage_data=triage_data,
        source_references=source_references,
    )
    kb_gap_notice = (
        "No relevant SOP passages were retrieved for the assessed domain; route for qualified human policy confirmation."
        if not source_references
        else (
            "Relevant passages were retrieved, but none are approved institutional SOPs; grounding remains Not Validated."
            if not approved_count
            else "Approved institutional SOP passages are available for qualified applicability review."
        )
    )
    return {
        "total_kb_documents": len(documents),
        "candidate_document_count": len(candidate_docs),
        "kb_doc_ids": [str(doc.get("doc_id", "UNKNOWN")) for doc in documents],
        "retrieved_count": len(source_references),
        "verified_count": sum(
            ref["authority_status"] == "Verified Public Reference"
            for ref in source_references
        ),
        "approved_sop_count": approved_count,
        "retrieved_sections": source_references,
        "missing_information": missing_information,
        "kb_gap_notice": kb_gap_notice,
        "grounding_status": "Validated" if approved_count else "Not Validated",
        "status": "Completed" if source_references else "Completed (No Relevant SOP Found)",
    }
