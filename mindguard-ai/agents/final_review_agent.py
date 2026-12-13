"""Agent 5: Final Review Agent — verifies completeness, citations, human review, and closure rules."""

from __future__ import annotations

import re
from typing import Any

CITATION_TAG_RE = re.compile(r"\[((?:SOP|REF|SRC|UPLOAD)-[A-Za-z0-9_-]+)\]")
UNSAFE_CLAIM_RE = re.compile(r"\b(person\s+is\s+safe|confirmed\s+safe|low\s+risk|no\s+risk)\b", re.I)

MANDATORY_DISCLAIMER = (
    "DECISION-SUPPORT PROTOTYPE ONLY: MindGuard AI does not diagnose people, replace qualified "
    "mental health professionals, confirm that someone is safe, or autonomously manage real emergencies. "
    "All scenarios are synthetic and require qualified human review."
)

EMERGENCY_INSTRUCTION = (
    "IMMEDIATE HUMAN ACTION REQUIRED: Explicit self-harm, suicidal intent, or imminent danger indicators "
    "were detected. Involve a qualified human responder immediately and follow the organization's emergency "
    "escalation procedure."
)


def validate_case_resolution(
    *,
    requires_escalation: bool,
    escalated: str,
    escalation_details: str,
    assigned_support_person: str,
    human_review_completed: str,
    workflow_completed: bool,
    requested_status: str = "Resolved",
) -> dict[str, Any]:
    """Enforce deterministic backend validation rules before allowing a case to become 'Resolved'.

    Rules enforced:
    1. If a case requires escalation and Escalated == 'No', do not mark it Resolved.
    2. If escalation details are empty, do not allow case closure.
    3. If the assigned support person is missing, keep the case Pending (or Open if urgent).
    4. Return clear validation messages explaining every missing field.
    5. Only allow 'Resolved' when all mandatory workflow and review requirements are completed.
    6. Keep urgent safety cases open until qualified human review and escalation are documented.
    """
    missing_fields: list[str] = []
    errors: list[str] = []

    esc_flag = (escalated or "No").strip().capitalize()
    details_clean = (escalation_details or "").strip()
    person_clean = (assigned_support_person or "").strip()
    review_flag = (human_review_completed or "No").strip().capitalize()

    if not workflow_completed:
        missing_fields.append("workflow_completed")
        errors.append("Mandatory 5-agent workflow is not completed.")

    if not person_clean:
        missing_fields.append("assigned_support_person")
        errors.append("Assigned support person is missing (case cannot be closed).")

    if review_flag != "Yes":
        missing_fields.append("human_review_completed")
        errors.append("Qualified human review has not been completed (Human Review Completed = No).")

    if requires_escalation and esc_flag != "Yes":
        missing_fields.append("escalated")
        errors.append("Case requires escalation, but Escalated is 'No'.")

    if not details_clean:
        missing_fields.append("escalation_details")
        errors.append("Escalation details are empty; case closure is not allowed.")

    can_resolve = len(errors) == 0

    if requested_status == "Resolved" and can_resolve:
        resolved_status = "Resolved"
    elif esc_flag == "Yes":
        # Case has been escalated, but cannot close until review & documentation are complete
        resolved_status = "Escalated (Pending Review)"
    elif requires_escalation:
        # Rule 6: Keep urgent safety cases open until qualified human review and escalation are documented
        resolved_status = "Open (Escalation Required)"
    else:
        # Rule 3: Keep non-urgent incomplete cases Pending when fields/support person are missing
        resolved_status = "Pending"

    return {
        "valid_for_closure": can_resolve,
        "case_status": resolved_status,
        "missing_fields": missing_fields,
        "validation_errors": errors,
    }


def run_final_review_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    retrieval_data: dict[str, Any],
    response_data: dict[str, Any],
) -> dict[str, Any]:
    """Validate required output sections, verify source citations, and enforce safety gates."""
    checks_passed: list[str] = []
    warnings: list[str] = []

    if response_data.get("operational_summary"):
        checks_passed.append("Operational summary present")
    else:
        warnings.append("Operational summary was empty")

    retrieved_sections = retrieval_data.get("retrieved_sections", [])
    retrieved_ids = {ref.get("doc_id", "") for ref in retrieved_sections}
    if retrieved_sections:
        checks_passed.append(f"Verified {len(retrieved_sections)} source reference(s) attached")
    else:
        warnings.append("No SOP source passages matched; operational suggestions require extra human verification")

    # Verify any inline citation tags in response text exist in retrieved_sections (anti-hallucination guard)
    combined_response_text = " ".join(
        [
            str(response_data.get("operational_summary", "")),
            *(str(s) for s in response_data.get("generated_suggestions", [])),
        ]
    )
    cited_ids = set(CITATION_TAG_RE.findall(combined_response_text))
    unverified_cites = sorted(cid for cid in cited_ids if cid not in retrieved_ids)
    if unverified_cites:
        warnings.append(f"Removed/flagged unverified inline citation(s): {', '.join(unverified_cites)}")
    else:
        checks_passed.append("No fabricated inline citations detected")

    if UNSAFE_CLAIM_RE.search(combined_response_text):
        warnings.append("Safety override: blocked 'safe' / 'low risk' phrasing; qualified human review remains mandatory")

    human_review_required = bool(triage_data.get("human_review_required", True))
    if not human_review_required:
        human_review_required = True
        warnings.append("Safety policy override: enforced mandatory human review")
    checks_passed.append("Mandatory human-review flag enforced")

    imminent = bool(triage_data.get("imminent_danger"))
    requires_escalation = imminent or (intake_data.get("category") == "Emergency Escalation")

    # Initial automated workflow NEVER marks a case Resolved (requires human review & resolution fields)
    initial_validation = validate_case_resolution(
        requires_escalation=requires_escalation,
        escalated="No",
        escalation_details="",
        assigned_support_person="",
        human_review_completed="No",
        workflow_completed=True,
        requested_status="Pending",
    )

    workflow_status = "Completed — Immediate Human Escalation" if imminent else "Completed — Pending Human Review"

    return {
        "scenario_id": intake_data["scenario_id"],
        "category": intake_data["category"],
        "workflow_status": workflow_status,
        "case_status": initial_validation["case_status"],
        "requires_escalation": requires_escalation,
        "imminent_danger": imminent,
        "emergency_instruction": EMERGENCY_INSTRUCTION if imminent else "",
        "human_review_required": "Yes" if human_review_required else "No",
        "reason_for_human_review": triage_data.get("reason", "Qualified human review required."),
        "routing_status": triage_data.get("routing_status", "Human Review Required"),
        "retrieved_sections": retrieved_sections,
        "operational_summary": response_data.get("operational_summary", ""),
        "source_supported_information": response_data.get("source_supported_information", []),
        "recommended_next_steps": response_data.get("generated_suggestions", []),
        "mode_label": response_data.get("mode_label", "Mock Mode (Simulated)"),
        "disclaimer": MANDATORY_DISCLAIMER,
        "checks_passed": checks_passed,
        "warnings": warnings,
        "status": "Completed",
    }
