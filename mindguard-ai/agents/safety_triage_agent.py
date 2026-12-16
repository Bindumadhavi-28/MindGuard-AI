"""Agent 2: route safety and urgency from the authoritative scenario assessment."""

from __future__ import annotations

from typing import Any

from agents.scenario_assessment import ScenarioAssessment


_LEGACY_PROFILES = {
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
}


def _triage_decision(assessment: ScenarioAssessment) -> tuple[str, str, str]:
    if assessment.immediate_human_intervention:
        return (
            "Immediate Human Escalation Required",
            "Immediate Human Safety Response",
            "Immediate Human Escalation Required",
        )
    if assessment.classification_uncertain:
        return (
            "Qualified Human Review Required — Classification Uncertain",
            "Uncertain Scenario — Human Clarification Required",
            "Routed to Uncertain Review",
        )
    if assessment.escalation_required:
        return (
            "Domain-Specific Human Review Required",
            "Qualified Human Review and Departmental Routing",
            "Routed to Human Review",
        )
    return (
        "Human Review Required",
        "Routine Domain Routing and Human Review",
        "Routed to Human Review",
    )


def run_safety_triage_agent(intake_data: dict[str, Any]) -> dict[str, Any]:
    """Apply non-diagnostic triage using the exact validated assessment from intake."""
    raw_assessment = intake_data.get("assessment")
    if not raw_assessment:
        raise ValueError("Safety triage requires the shared scenario assessment from Intake.")
    assessment = ScenarioAssessment.model_validate(raw_assessment)
    if assessment.scenario_id != intake_data.get("scenario_id"):
        raise ValueError("Scenario assessment ID does not match the intake Scenario ID.")

    routing_status, decision, status = _triage_decision(assessment)
    canonical_profile = assessment.domain_profile
    legacy_profile = _LEGACY_PROFILES.get(canonical_profile, canonical_profile)
    indicators = [item.text for item in assessment.safety_indicators]
    evidence = [item.text for item in assessment.supporting_evidence]
    concerns = [
        f"{assessment.primary_domain}: {assessment.incident_type}",
        *(f"Secondary concern: {item}" for item in assessment.secondary_concerns),
    ]
    concern_nature = assessment.incident_type
    if "Student Safeguarding" in assessment.secondary_concerns and assessment.primary_domain == "Digital Privacy":
        concern_nature = f"{assessment.incident_type}; Online Harassment / Safeguarding Concern"
    if assessment.classification_uncertain:
        concerns.append("Classification uncertainty requires qualified human clarification.")

    if assessment.immediate_human_intervention:
        reason = (
            f"Explicit immediate safety indicator(s) were found in the scenario ({', '.join(indicators)}). "
            "A qualified human responder should act promptly under verified local emergency procedures. "
            "Automated triage cannot determine that anyone is safe."
        )
    elif assessment.classification_uncertain:
        reason = (
            "The available scenario evidence does not establish a confident domain. Request qualified human "
            "clarification; do not assume an emergency, and do not infer that anyone is safe."
        )
    elif assessment.domain_profile == "financial_fraud_response":
        reason = (
            "The scenario describes suspected payment fraud indicators; the allegation is not confirmed. "
            f"Verify the transaction and reporting route with authorized Finance/Accounts using stated evidence "
            f"({', '.join(evidence)}). This is not a diagnosis or a determination that anyone is safe."
        )
    else:
        reason = (
            f"Route as {assessment.primary_domain} based on the stated evidence "
            f"({', '.join(evidence) or 'scenario facts recorded in the assessment'}). "
            "This is not a diagnosis or a determination that anyone is safe."
        )

    return {
        "scenario_profile": legacy_profile,
        "domain_profile": canonical_profile,
        "scenario_domain": intake_data.get("category", assessment.primary_domain),
        "primary_domain": assessment.primary_domain,
        "incident_type": assessment.incident_type,
        "classification_confidence": assessment.classification_confidence,
        "classification_uncertain": assessment.classification_uncertain,
        "concern_nature": concern_nature,
        "description_derived_concern": concerns[0],
        "triage_decision": decision,
        "is_mental_health_crisis": (
            canonical_profile == "mental_wellness"
            and assessment.immediate_human_intervention
        ),
        "first_responder_role": (
            "Qualified emergency / wellbeing responder (verify local procedures)"
            if assessment.immediate_human_intervention
            and any(
                "self-harm" in indicator.kind.lower()
                for indicator in assessment.safety_indicators
            )
            else assessment.recommended_first_responder
        ),
        "primary_setting": assessment.primary_setting or "Setting not specified",
        "identified_concerns": concerns,
        "imminent_danger": assessment.immediate_human_intervention,
        "escalation_required": assessment.escalation_required,
        "human_review_required": assessment.human_review_required,
        "routing_status": routing_status,
        "reason": reason,
        "indicators_found": indicators,
        "supporting_evidence": evidence,
        "uncertainty_reasons": assessment.uncertainty_reasons,
        "missing_information": assessment.missing_information,
        "status": status,
    }
