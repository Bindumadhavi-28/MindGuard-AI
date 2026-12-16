"""Agent 5: validate scenario consistency, source authority, completeness and case closure."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from agents.scenario_assessment import ScenarioAssessment
from agents.sop_retrieval_agent import supports_assessed_domain

CITATION_TAG_RE = re.compile(r"\[((?:SOP|REF|SRC|UPLOAD|MG)-[A-Za-z0-9_-]+)\]")
UNSAFE_CLAIM_RE = re.compile(
    r"\b(person\s+is\s+safe|student\s+is\s+safe|confirmed\s+safe|low\s+risk|no\s+risk)\b",
    re.I,
)
DIRECT_OFFENDER_CONTACT_RE = re.compile(
    r"\b(?:contact|call|message|approach|confront|notify)\b.{0,60}\b"
    r"(?:alleged|suspected|offending|offender|perpetrator|sender|accused)\b",
    re.I,
)
NEGATION_PREFIX_RE = re.compile(
    r"(?:\b(?:do|does|did)\s+not\b|don't|never|cannot|not\s+label|not\s+assume|"
    r"prohibits|\bwithout\b.{0,50}\b(?:assum\w*|presum\w*|declar\w*|claim\w*))",
    re.I,
)
MANDATORY_DISCLAIMER = (
    "DECISION-SUPPORT PROTOTYPE ONLY: MindGuard AI does not diagnose, declare any person safe, "
    "or replace qualified responders, emergency services, or approved institutional policies. "
    "Synthetic scenarios require qualified human review."
)
EMERGENCY_INSTRUCTION = (
    "IMMEDIATE HUMAN ACTION REQUIRED: explicit urgent safety indicators were detected. "
    "Involve a qualified human responder and follow verified local emergency procedures."
)
REQUIRED_STEP_FIELDS = (
    "step_number",
    "responsible_person",
    "action",
    "instructions",
    "notify_whom",
    "expected_outcome",
    "escalation_condition",
    "reason",
    "sop_reference",
    "status",
)
REQUIRED_PROCEDURE_ACTIONS = (
    "Incident Reporting",
    "Initial Assessment",
    "Immediate Actions",
    "Responsible Person",
    "SOP-Based Procedure",
    "Escalation",
    "Follow-Up",
    "Documentation and Closure",
)
DOMAIN_ACTION_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    "financial_fraud_response": (
        ("payment", "transaction", "fee", "receipt"),
        ("finance", "accounts"),
        ("bank", "payment provider", "fraud report", "dispute"),
    ),
    "digital_privacy": (
        ("privacy", "confidential", "non-consensual", "private photograph", "private message"),
        ("evidence", "timestamp", "url", "document the report"),
        ("platform", "content removal", "safeguarding", "reporting"),
    ),
    "cybersecurity": (
        ("account", "login", "unauthorized access", "compromised"),
        ("it security", "security team"),
        ("containment", "recovery", "incident", "notification"),
    ),
    "transportation_safety": (
        ("driver", "vehicle", "transport"),
        ("passenger", "safety"),
        ("route", "incident", "coordinator", "document"),
    ),
    "laboratory_chemical_incident": (
        ("chemical", "spill", "substance"),
        ("laboratory", "safety data sheet"),
        ("exposure", "avoid contact", "keep people away", "do not handle"),
    ),
    "fire_safety_incident": (
        ("fire", "smoke", "alarm"),
        ("evacuation", "evacuate", "building safety"),
        ("responder", "emergency"),
    ),
    "electrical_infrastructure": (
        ("electrical", "wiring", "electric"),
        ("facilities", "safety officer"),
        ("isolate", "restrict access", "hazard"),
    ),
    "medical_emergency": (
        ("medical", "symptom", "injury", "unconscious"),
        ("trained medical responder", "first-aid lead", "medical responder"),
        ("emergency", "handoff", "location"),
    ),
    "food_safety": (
        ("food", "meal", "cafeteria", "canteen"),
        ("food safety", "canteen manager", "food-safety officer"),
        ("symptom", "medical assessment", "qualified medical responder", "do not taste"),
    ),
    "student_safeguarding": (
        ("harassment", "bullying", "safeguarding", "ragging"),
        ("confidential", "privacy", "protective"),
        ("report", "reviewer", "institution"),
    ),
    "scholarship_financial_aid": (
        ("scholarship", "grant", "financial aid"),
        ("scholarship office", "financial aid office"),
        ("payment", "disbursement", "status"),
    ),
    "academic_distress": (
        ("academic", "exam", "coursework", "sleep", "study"),
        ("wellbeing", "counsell", "counsel", "support"),
        ("teacher", "advisor", "follow-up", "human review"),
    ),
    "mental_wellness": (
        ("distress", "self-harm", "suicidal", "wellbeing", "emotional"),
        ("qualified", "counsell", "counsel", "support"),
        ("urgent", "immediate", "human", "escalation"),
    ),
    "academic_administration": (
        ("registration", "attendance", "coursework", "exam"),
        ("registrar", "academic administration"),
        ("record", "verify", "office"),
    ),
    "hostel_facility_management": (
        ("hostel", "dormitory", "residential"),
        ("maintenance", "facility", "repair"),
        ("hazard", "report", "facilities"),
    ),
    "general_support": (
        ("clarify", "confirm", "missing information"),
        ("qualified human", "human review", "reviewer"),
    ),
}


def _collect_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _collect_strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _collect_strings(item)]
    return []


def _has_affirmative_match(pattern: re.Pattern[str], text: str) -> bool:
    for match in pattern.finditer(text):
        prefix = text[max(0, match.start() - 70) : match.start()]
        if not NEGATION_PREFIX_RE.search(prefix):
            return True
    return False


def _procedure_supports_domain(profile: str, procedure_text: str) -> bool:
    groups = DOMAIN_ACTION_GROUPS.get(profile, ())
    return sum(
        any(term in procedure_text for term in group)
        for group in groups
    ) >= min(2, len(groups))


def validate_case_resolution(
    *,
    requires_escalation: bool,
    escalated: str = "No",
    escalation_details: str,
    assigned_support_person: str,
    human_review_completed: str,
    workflow_completed: bool,
    requested_status: str = "Resolved",
    followup_24h_status: str = "",
    followup_7d_status: str = "",
    reviewer_identity: str = "",
    reviewer_authority: str = "",
    review_documentation: str = "",
    resolution_documentation: str = "",
    escalation_initiated: str = "Not Recorded",
    human_handoff_completed: str = "Not Recorded",
    handoff_recipient: str = "",
    handoff_timestamp: str = "",
    handoff_channel: str = "",
    handoff_acknowledged: str = "No",
) -> dict[str, Any]:
    """Block closure unless review, follow-up, and any required verified handoff are complete.

    The legacy `escalated` value is accepted for callers but never proves a handoff.
    """
    missing: list[str] = []
    errors: list[str] = []
    status_values = {
        "yes": "Yes",
        "no": "No",
        "not recorded": "Not Recorded",
    }

    def normalize_status(value: str, default: str = "Not Recorded") -> str:
        return status_values.get((value or "").strip().casefold(), default)

    initiation_flag = normalize_status(escalation_initiated)
    handoff_flag = normalize_status(human_handoff_completed)
    acknowledgement_flag = normalize_status(handoff_acknowledged, "No")
    details = (escalation_details or "").strip()
    recipient = (handoff_recipient or "").strip()
    timestamp = (handoff_timestamp or "").strip()
    channel = (handoff_channel or "").strip()
    person = (assigned_support_person or "").strip()
    review_flag = (human_review_completed or "No").strip().capitalize()
    f24 = (followup_24h_status or "Pending").strip().capitalize()
    f7 = (followup_7d_status or "Pending").strip().capitalize()

    handoff_errors: list[tuple[str, str]] = []
    initiation_valid = initiation_flag == "Yes" and len(details) >= 20
    if initiation_flag == "Yes" and not initiation_valid:
        handoff_errors.append(
            ("escalation_details", "Escalation initiation requires meaningful action documentation.")
        )
    if handoff_flag == "Yes":
        if initiation_flag != "Yes" or not initiation_valid:
            handoff_errors.append(
                ("escalation_initiated", "Escalation must be documented as initiated before handoff completion.")
            )
        if not recipient:
            handoff_errors.append(("handoff_recipient", "Receiving responder identity or role is required."))
        if not timestamp:
            handoff_errors.append(("handoff_timestamp", "Handoff date and time are required."))
        else:
            try:
                parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
                if parsed_timestamp.tzinfo is None:
                    handoff_errors.append(
                        ("handoff_timestamp", "Handoff date and time must include a timezone offset.")
                    )
            except ValueError:
                handoff_errors.append(
                    ("handoff_timestamp", "Handoff date and time must use a valid ISO-8601 timestamp.")
                )
        if not channel:
            handoff_errors.append(("handoff_channel", "Handoff communication channel is required."))
        if acknowledgement_flag != "Yes":
            handoff_errors.append(
                ("handoff_acknowledged", "Receiving responder acknowledgement is required.")
            )
        if len(details) < 20:
            handoff_errors.append(
                ("escalation_details", "Meaningful handoff documentation (at least 20 characters) is required.")
            )

    handoff_valid = handoff_flag == "Yes" and not handoff_errors
    effective_initiation = (
        "Yes" if initiation_valid else "No" if initiation_flag == "Yes" else initiation_flag
    )
    effective_handoff = (
        "Yes" if handoff_valid else "No" if handoff_flag == "Yes" else handoff_flag
    )

    requirements = (
        (bool(workflow_completed), "workflow_completed", "Mandatory five-agent workflow is incomplete."),
        (bool(person), "assigned_support_person", "An assigned support person is required."),
        (review_flag == "Yes", "human_review_completed", "Qualified human review must be completed."),
        (bool(reviewer_identity.strip()), "reviewer_identity", "Reviewer identity is required."),
        (bool(reviewer_authority.strip()), "reviewer_authority", "Reviewer authority/role must be recorded."),
        (
            len(review_documentation.strip()) >= 20,
            "review_documentation",
            "Meaningful review documentation (at least 20 characters) is required.",
        ),
        (
            len(resolution_documentation.strip()) >= 20,
            "resolution_documentation",
            "Meaningful resolution documentation (at least 20 characters) is required.",
        ),
        (f24 == "Completed", "followup_24h_status", "24-hour follow-up must be documented as Completed."),
        (f7 == "Completed", "followup_7d_status", "7-day follow-up must be documented as Completed."),
    )
    for passed, field, message in requirements:
        if not passed:
            missing.append(field)
            errors.append(message)
    for field, message in handoff_errors:
        missing.append(field)
        errors.append(message)
    if requested_status == "Resolved" and requires_escalation:
        if effective_initiation != "Yes":
            missing.append("escalation_initiated")
            errors.append("Required escalation has not been documented as initiated.")
        if effective_handoff != "Yes":
            missing.append("human_handoff_completed")
            errors.append("Required human handoff is not completed with validated documentation.")

    can_resolve = not errors
    if requested_status == "Resolved" and can_resolve:
        case_status = "Resolved"
    elif requires_escalation:
        if effective_initiation != "Yes":
            case_status = "Open (Escalation Required)"
        elif effective_handoff != "Yes":
            case_status = "Escalation Initiated (Handoff Pending)"
        else:
            case_status = "Escalated (Pending Review)"
    elif effective_handoff == "Yes":
        case_status = "Escalated (Pending Review)"
    elif effective_initiation == "Yes":
        case_status = "Escalation Initiated (Handoff Pending)"
    else:
        case_status = "Pending"
    return {
        "valid_for_closure": can_resolve,
        "case_status": case_status,
        "missing_fields": list(dict.fromkeys(missing)),
        "validation_errors": list(dict.fromkeys(errors)),
        "followup_24h_status": followup_24h_status or "Pending",
        "followup_7d_status": followup_7d_status or "Pending",
        "escalation_initiated": effective_initiation,
        "human_handoff_completed": effective_handoff,
        "handoff_documentation_valid": handoff_valid,
        "handoff_missing_fields": list(dict.fromkeys(field for field, _ in handoff_errors)),
        "handoff_validation_errors": list(dict.fromkeys(message for _, message in handoff_errors)),
    }


def run_final_review_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    retrieval_data: dict[str, Any],
    response_data: dict[str, Any],
) -> dict[str, Any]:
    """Reject mismatched procedures; require relevant approved SOP evidence for completion."""
    warnings: list[str] = []
    blocked_reasons: list[str] = []
    missing_sections: list[str] = []
    unsupported_flags: list[str] = []
    checks_passed: list[str] = []

    raw_assessment = intake_data.get("assessment")
    if not raw_assessment:
        raise ValueError("Final review requires the shared assessment from Intake.")
    assessment = ScenarioAssessment.model_validate(raw_assessment)
    if assessment.scenario_id != intake_data.get("scenario_id"):
        raise ValueError("Final review assessment ID does not match the intake Scenario ID.")

    summary = str(response_data.get("operational_summary", "")).strip()
    steps = response_data.get("operational_steps") or []
    immediate = response_data.get("immediate_action") or {}
    comms = response_data.get("escalation_and_communication") or {}
    follow_up = response_data.get("follow_up_procedure") or []
    scenario_understanding = response_data.get("scenario_understanding") or {}
    if summary:
        checks_passed.append("Operational summary present")
    else:
        missing_sections.append("Operational Summary")
        blocked_reasons.append("Operational summary missing")

    incomplete_steps = [
        idx
        for idx, step in enumerate(steps, start=1)
        if not isinstance(step, dict)
        or any(not str(step.get(field, "")).strip() for field in REQUIRED_STEP_FIELDS)
    ]
    if not steps:
        missing_sections.append("Step-by-Step Operational Procedure")
    elif incomplete_steps:
        missing_sections.append("Complete Step Fields")
        warnings.append(f"Step(s) {incomplete_steps} have missing required fields.")
    else:
        checks_passed.append(f"All {len(steps)} procedure steps contain required fields.")
    if len(steps) != len(REQUIRED_PROCEDURE_ACTIONS) or tuple(
        str(step.get("title") or step.get("action", "")).strip()
        for step in steps
        if isinstance(step, dict)
    ) != REQUIRED_PROCEDURE_ACTIONS:
        missing_sections.append("Required Eight-Step Procedure Structure")
        warnings.append(
            "The procedure must contain the eight required operational actions in order."
        )
    else:
        checks_passed.append("All eight required operational actions are present in order.")
    if not all(immediate.get(key) for key in ("first_responder", "what_to_do", "what_to_avoid", "immediate_support_required")):
        missing_sections.append("Immediate Action Details")
    if not comms.get("escalation_necessary") or not comms.get("whom_to_inform"):
        missing_sections.append("Escalation and Communication")
    if not follow_up:
        missing_sections.append("Follow-up Procedure")

    expected_domain = assessment.primary_domain
    reported_domain = str(
        scenario_understanding.get("primary_domain")
        or scenario_understanding.get("auto_domain")
        or ""
    ).strip()
    if reported_domain != expected_domain:
        message = (
            f"Generated scenario domain '{reported_domain or 'missing'}' does not match "
            f"the shared assessment domain '{expected_domain}'."
        )
        warnings.append(message)
        unsupported_flags.append(message)
        missing_sections.append("Scenario Classification Match")
        blocked_reasons.append(message)

    scenario_text = str(intake_data.get("normalized_description", ""))
    procedure_text = " ".join(
        _collect_strings(
            {
                "immediate_action": immediate,
                "operational_steps": steps,
                "escalation": comms,
                "follow_up": follow_up,
            }
        )
    ).lower()
    if not scenario_text or not _procedure_supports_domain(
        assessment.domain_profile, procedure_text
    ):
        message = "Generated actions do not adequately reflect the assessed scenario domain."
        warnings.append(message)
        unsupported_flags.append(message)
        missing_sections.append("Scenario-to-Procedure Relevance")
        blocked_reasons.append(message)
    else:
        checks_passed.append("Procedure actions reference the assessed scenario domain.")

    raw_sections = retrieval_data.get("retrieved_sections", [])
    kb_ids = set(str(item) for item in retrieval_data.get("kb_doc_ids", []))
    relevant_sections = [
        section
        for section in raw_sections
        if section.get("source_doc_id", section.get("doc_id")) in kb_ids
        and section.get("domain_profile") == assessment.domain_profile
        and supports_assessed_domain(assessment.domain_profile, section)
    ]
    if len(relevant_sections) != len(raw_sections):
        rejected_ids = sorted(
            {
                str(section.get("source_doc_id", section.get("doc_id", "UNKNOWN")))
                for section in raw_sections
                if section not in relevant_sections
            }
        )
        message = (
            "Retrieved SOP passage could not be verified against the loaded KB or assessed "
            f"domain. Rejected source ID(s): {', '.join(rejected_ids) or 'unknown'}."
        )
        warnings.append(message)
        unsupported_flags.append(message)
        missing_sections.append("Domain-Relevant SOP Support")
        blocked_reasons.append(message)
    if raw_sections and not retrieval_data.get("kb_doc_ids"):
        message = "Retrieved SOP passage could not be verified against the loaded knowledge base inventory."
        warnings.append(message)
        unsupported_flags.append(message)
        blocked_reasons.append(message)

    citation_text = " ".join(_collect_strings(response_data))
    cited_ids = set(CITATION_TAG_RE.findall(citation_text))
    retrieved_ids = {str(section.get("doc_id", "")) for section in relevant_sections}
    unknown_citations = cited_ids - retrieved_ids
    if unknown_citations:
        message = "SOP reference(s) are missing or fabricated: " + ", ".join(sorted(unknown_citations))
        warnings.append(message)
        unsupported_flags.append(message)
        blocked_reasons.append(message)
    else:
        checks_passed.append("No fabricated or unretrieved citations detected.")

    approved_sections = [
        section
        for section in relevant_sections
        if section.get("is_approved_institutional_sop") is True
    ]
    grounding_validated = bool(approved_sections) and not unknown_citations
    if not grounding_validated:
        message = (
            "SOP Grounding: Not Validated. No relevant approved institutional SOP passage "
            "supports the generated procedure."
        )
        warnings.append(message)
        unsupported_flags.append(message)
        missing_sections.append("Approved Relevant SOP Grounding")
    else:
        checks_passed.append("Relevant approved institutional SOP passages are available.")

    all_response_text = " ".join(_collect_strings(response_data))
    if _has_affirmative_match(UNSAFE_CLAIM_RE, all_response_text):
        message = "Safety override: unsafe affirmative 'safe' or 'low risk' claim detected."
        warnings.append(message)
        blocked_reasons.append(message)
    if _has_affirmative_match(DIRECT_OFFENDER_CONTACT_RE, all_response_text):
        message = "Procedure instructs direct contact with an alleged person; use a qualified verified channel instead."
        warnings.append(message)
        unsupported_flags.append(message)
        missing_sections.append("Safe Reporting and Contact")
        blocked_reasons.append(message)

    requires_escalation = bool(
        triage_data.get("escalation_required") or triage_data.get("imminent_danger")
    )
    initial_validation = validate_case_resolution(
        requires_escalation=requires_escalation,
        escalated="No",
        escalation_details="",
        assigned_support_person="",
        human_review_completed="No",
        workflow_completed=True,
        requested_status="Pending",
        escalation_initiated="No",
        human_handoff_completed="No",
    )
    missing_information = list(retrieval_data.get("missing_information", []))
    if assessment.classification_uncertain:
        missing_sections.append("Qualified Classification Confirmation")
    missing_sections = list(dict.fromkeys(missing_sections))
    completeness_passed = not missing_sections and not blocked_reasons
    response_blocked = bool(blocked_reasons)
    if response_blocked:
        workflow_status = "Blocked — Final Review Rejected Procedure"
    elif completeness_passed:
        workflow_status = "Validated — Pending Mandatory Human Review"
    else:
        workflow_status = "Incomplete — Human Policy Confirmation Required"

    operational_procedure = {
        "1_scenario_understanding": scenario_understanding,
        "2_immediate_action": immediate,
        "3_step_by_step_procedure": steps,
        "4_escalation_and_communication": comms,
        "5_sop_references": {
            "documents": relevant_sections,
            "missing_information": missing_information,
            "grounding_status": "Validated" if grounding_validated else "Not Validated",
        },
        "6_follow_up_procedure": follow_up,
        "7_human_review": {
            "human_review_required": "Yes",
            "requires_escalation": "Yes" if requires_escalation else "No",
            "escalation_initiated": "No",
            "human_handoff_completed": "No",
            "case_status": initial_validation["case_status"],
            "reason": triage_data.get("reason", "Qualified human review required."),
            "guidance": response_data.get("human_review_guidance", "Qualified human review is required."),
        },
        "8_safety_disclaimer": MANDATORY_DISCLAIMER,
    }
    return {
        "scenario_id": assessment.scenario_id,
        "category": intake_data.get("category", expected_domain),
        "primary_domain": expected_domain,
        "classification_confidence": assessment.classification_confidence,
        "workflow_status": workflow_status,
        "case_status": initial_validation["case_status"],
        "requires_escalation": requires_escalation,
        "escalation_initiated": "No",
        "human_handoff_completed": "No",
        "imminent_danger": bool(triage_data.get("imminent_danger")),
        "emergency_instruction": EMERGENCY_INSTRUCTION if triage_data.get("imminent_danger") else "",
        "human_review_required": "Yes",
        "reason_for_human_review": triage_data.get("reason", "Qualified human review required."),
        "routing_status": triage_data.get("routing_status", "Human Review Required"),
        "retrieved_sections": relevant_sections,
        "missing_information": missing_information,
        "kb_gap_notice": retrieval_data.get("kb_gap_notice", "Human policy confirmation is required."),
        "operational_procedure": operational_procedure,
        "operational_summary": summary,
        "source_supported_information": response_data.get("source_supported_information", []),
        "recommended_next_steps": response_data.get("generated_suggestions", []),
        "mode_label": response_data.get("mode_label", "Mock Mode (Simulated)"),
        "disclaimer": MANDATORY_DISCLAIMER,
        "checks_passed": checks_passed,
        "warnings": warnings,
        "completeness_passed": completeness_passed,
        "procedure_complete": "Yes" if completeness_passed else "No",
        "missing_sections": missing_sections,
        "grounding_validated": grounding_validated,
        "sop_grounding_status": "Validated" if grounding_validated else "Not Validated",
        "step_grounding": [],
        "scenario_match_validated": not any(
            "Scenario" in section or "Classification" in section
            for section in missing_sections
        ),
        "classification_uncertain": assessment.classification_uncertain,
        "unsupported_flags": unsupported_flags,
        "response_blocked": response_blocked,
        "blocked_reason": "; ".join(blocked_reasons),
        "status": "Blocked" if response_blocked else "Incomplete" if not completeness_passed else "Validated",
    }
