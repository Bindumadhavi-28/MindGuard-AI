"""Shared-assessment response generation for deterministic Mock and optional Groq modes."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from groq import APIError, Groq

load_dotenv()

SAFETY_DISCLAIMER_TEXT = (
    "DECISION-SUPPORT PROTOTYPE ONLY: MindGuard AI does not diagnose, determine that anyone is safe, "
    "or replace qualified responders, emergency services, or approved institutional policies. "
    "All scenarios are synthetic and require qualified human review."
)


class LLMServiceError(RuntimeError):
    """Raised when live Groq LLM execution fails or is misconfigured."""


def resolve_groq_api_key() -> str:
    """Safely read GROQ_API_KEY from the environment or configured Streamlit secrets."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st
    except ImportError:
        return ""
    try:
        return str(st.secrets["GROQ_API_KEY"]).strip()
    except (KeyError, FileNotFoundError, PermissionError, OSError):
        return ""


def _domain_guidance(profile: str) -> tuple[str, str, list[tuple[str, str, str]], list[str]]:
    """Return bounded generic actions for the assessed domain, not a scenario-specific script."""
    guidance: dict[str, tuple[str, str, list[tuple[str, str, str]], list[str]]] = {
        "financial_fraud_response": (
            "Treat the payment request as suspected and not confirmed fraud until verified.",
            "Limit further payment exposure and retain the original transaction evidence without altering it.",
            [
                ("Document the reported complaint", "Record the timeline and payment channel; preserve the payment receipt and transaction ID if available.", "Authorized institutional case reviewer"),
                ("Verify through official Finance/Accounts", "Use an independently verified institutional channel to confirm whether the payment request and recipient were authorized.", "Finance / Accounts and designated fraud-response authority"),
                ("Complete institutional notification and assess a preventive student notice", "Ask the bank or payment provider about its official dispute/reporting process. Use only independently verified fraud-reporting channels and share any preventive notice with other students through an authorized communications owner.", "Authorized institutional incident owner"),
            ],
            ["Check for further payment attempts within 24 hours.", "Record the bank/provider and institutional follow-up outcome, then confirm outstanding actions at 7 days; do not promise recovery or a refund."],
        ),
        "digital_privacy": (
            "Protect the affected person's privacy and avoid increasing distribution of non-consensually shared content.",
            "Use a private, qualified institutional contact; preserve only necessary factual details such as URLs, timestamps, account identifiers and report references. Do not copy or redistribute intimate images or messages.",
            [
                ("Limit exposure and document the report", "Record the reported private photographs/messages, where they appeared, and available timestamps without downloading, forwarding or reproducing content.", "Designated Privacy / Safeguarding reviewer"),
                ("Use verified institutional and platform channels", "Ask the authorized privacy/safeguarding role to assess reporting and content-removal options using verified platform processes.", "Designated institutional authority and platform reporting channel"),
                ("Maintain confidentiality and protection", "Restrict case details to staff who need them and offer protective support. Do not contact or confront the alleged sender or alleged offender.", "Qualified human reviewer"),
            ],
            ["Check whether further sharing or harassment is occurring through a confidential channel.", "Document any platform or institutional action and offer a follow-up contact to the affected person."],
        ),
        "cybersecurity": (
            "Treat the account activity as a suspected security incident pending IT verification.",
            "Avoid using potentially compromised channels for sensitive communication; preserve relevant alert details without changing or deleting evidence.",
            [
                ("Record account indicators", "Capture reported login alerts, timestamps and affected account identifiers without collecting passwords or authentication codes.", "IT Security / designated account-security responder"),
                ("Request authorized account protection", "Route through the institution's verified IT security channel for account containment and recovery guidance.", "IT Security"),
                ("Review scope and notification", "Have the authorized security owner assess affected data and any required institutional notification under verified policy.", "IT Security and designated privacy authority"),
            ],
            ["Confirm with the account holder through a verified channel whether access has been restored.", "Record the security team's findings and any remaining containment tasks."],
        ),
        "transportation_safety": (
            "Prioritize passenger safety and avoid interfering with a moving vehicle.",
            "If the unsafe driving is ongoing, notify the designated transport safety role through a safe, verified channel; do not approach or distract the driver while the vehicle is moving.",
            [
                ("Record the observed transport concern", "Document the time, route or vehicle identifier if stated, and the reported unsafe behavior; distinguish observation from inference.", "Transport Coordinator / Transport Safety Officer"),
                ("Escalate through authorized transport oversight", "Request a qualified transport safety review and any interim control authorized by local policy.", "Transport Coordinator / Transport Safety Officer"),
                ("Assess immediate danger", "If a collision, injury or immediate danger is reported, involve trained emergency responders through verified local procedures.", "Trained emergency responder"),
            ],
            ["Confirm that the report reached the authorized transport role.", "Document the safety review and any corrective action confirmed by that role."],
        ),
        "laboratory_chemical_incident": (
            "Treat an unidentified laboratory spill as a hazard; do not handle, mix or attempt to clean it.",
            "Keep people away from the affected area and alert a trained laboratory safety responder; follow the applicable safety data sheet and local procedure.",
            [
                ("Keep people clear of the affected area", "Avoid contact with the unknown substance and do not direct untrained people to clean or identify it.", "Laboratory Safety Officer / Laboratory In-Charge"),
                ("Provide facts to trained safety staff", "Report the location, substance uncertainty and any reported exposure; defer handling decisions to trained responders and the applicable safety data sheet.", "Laboratory Safety Officer"),
                ("Escalate any exposure or worsening hazard", "If exposure, injury, fire or acute symptoms are reported, involve trained emergency responders under verified local procedures.", "Trained medical and laboratory emergency responders"),
            ],
            ["Confirm that trained staff assessed the area before normal access resumes.", "Record the incident handoff and any required safety review."],
        ),
        "fire_safety_incident": (
            "Treat a reported fire, smoke or alarm as an immediate building-safety concern.",
            "Follow the verified local fire plan and move people away from danger without delaying trained responders.",
            [
                ("Initiate the verified local response", "Use the building's approved alarm and evacuation procedure; do not invent routes or assembly locations.", "Designated Fire / Building Safety Officer"),
                ("Account for affected people", "Provide responders only confirmed observations and identify any reported person needing assistance.", "Building safety responders"),
                ("Request emergency assistance as indicated", "Use verified emergency procedures if fire, smoke, injury or danger is active.", "Trained emergency responder"),
            ],
            ["Confirm the authorized building safety owner has cleared re-entry.", "Record the incident handoff and any required building review."],
        ),
        "electrical_infrastructure": (
            "Treat exposed wiring, sparks or electrical shock as an immediate hazard.",
            "Keep people away; do not touch the equipment or attempt repairs. Only authorized staff should isolate power under local safety procedures.",
            [
                ("Restrict access to the reported hazard", "Warn people nearby using a safe method and do not touch wiring, outlets or affected equipment.", "Facilities / Electrical Safety Officer"),
                ("Request authorized facilities assessment", "Report the location and observed condition to the verified facilities/electrical safety role.", "Facilities / Electrical Safety Officer"),
                ("Escalate injury or active danger", "If shock, fire or injury is reported, involve trained emergency responders under verified local procedures.", "Trained emergency responder"),
            ],
            ["Confirm access remains restricted until an authorized person assesses the hazard.", "Record the repair or safety clearance confirmed by facilities."],
        ),
        "medical_emergency": (
            "Treat the reported medical event as requiring prompt assessment by a trained responder.",
            "Contact a trained medical responder and follow verified local emergency procedures; do not diagnose or provide treatment instructions.",
            [
                ("Connect to trained medical help", "Relay the reported symptoms, location and timing to a trained medical responder without making a diagnosis.", "Trained medical responder / event first-aid lead"),
                ("Support a safe handoff", "Keep access available for responders and share only relevant observed facts.", "Trained medical responder"),
                ("Escalate if the event is acute or worsening", "Use verified local emergency procedures when loss of consciousness, severe symptoms or immediate danger is reported.", "Trained medical responder and emergency services"),
            ],
            ["Confirm that a trained responder accepted the handoff.", "Document only the operational handoff and follow-up requested by the authorized responder."],
        ),
        "student_safeguarding": (
            "Treat the report as a safeguarding concern and protect confidentiality.",
            "Offer a private reporting channel, check for immediate danger, and do not arrange direct confrontation with the alleged person.",
            [
                ("Hear and document the concern", "Record the reporting person's account and immediate support request without pressuring for unnecessary detail; route through the designated student safeguarding / anti-bullying channel after local confirmation.", "Designated Student Safeguarding / Harassment reviewer"),
                ("Consider protective support", "Ask the qualified reviewer to assess proportionate interim safeguards and confidentiality needs under local policy.", "Designated institutional safeguarding authority"),
                ("Escalate immediate danger", "If immediate threat, injury or urgent safety concern is reported, use verified emergency procedures.", "Trained emergency responder"),
            ],
            ["Agree on a confidential follow-up contact.", "Record review decisions, support offered and any escalation handoff."],
        ),
        "scholarship_financial_aid": (
            "Treat the payment delay as an administrative matter unless the scenario provides evidence of fraud or immediate harm.",
            "Document the reported award and payment status without assuming a cause or promising a date.",
            [
                ("Record the payment concern", "Note the relevant award reference and reported status; avoid collecting unnecessary financial identifiers.", "Scholarship / Financial Aid Office"),
                ("Verify status through the official office", "Ask the authorized scholarship role to check the application or disbursement through its normal verified process.", "Scholarship / Financial Aid Office"),
                ("Explain the confirmed next step", "Communicate only a status or timeline confirmed by the responsible office.", "Authorized scholarship case owner"),
            ],
            ["Follow up through the assigned office using its confirmed process.", "Record the verified status and any further action requested."],
        ),
        "academic_distress": (
            "Receive the student's academic concern privately, listen without judgment, and clarify what academic support is wanted.",
            "Do not diagnose, assume the student is safe, or treat ordinary academic difficulty alone as an emergency. If immediate danger is disclosed, use verified local procedures and involve a qualified human responder.",
            [
                ("Listen and clarify immediate needs", "Let the student explain examination results, academic pressure, concentration difficulties, and requested support without minimizing concerns or making clinical claims.", "Faculty Mentor / Student Support Coordinator (confirm locally)"),
                ("Offer academic and wellbeing support options", "Discuss locally confirmed mentoring, study planning, and academic guidance. Offer a qualified counsellor or wellbeing referral only if appropriate and accepted.", "Faculty Mentor / Student Support Coordinator; qualified wellbeing professional if accepted"),
                ("Agree on practical next steps", "Assign a human support owner, record only necessary facts confidentially, and agree an appropriate follow-up based on the student's needs and local workflow.", "Assigned support person"),
            ],
            ["Agree on a human follow-up time based on the person's needs and local workflow.", "Revisit academic support and wellbeing referral without presuming resolution."],
        ),
        "mental_wellness": (
            "Treat the stated wellbeing concern seriously without diagnosing or claiming the person is safe.",
            "Arrange a private, supportive human contact; if immediate danger is indicated, use verified emergency procedures.",
            [
                ("Listen and clarify the immediate concern", "Use non-judgmental listening and ask what support is wanted; do not diagnose.", "Qualified wellbeing professional or designated support contact"),
                ("Connect to qualified human support", "Offer an appropriate verified support pathway and follow local confidentiality requirements.", "Qualified wellbeing professional"),
                ("Escalate urgent safety indicators", "If self-harm intent, acute danger or medical emergency is reported, use verified emergency procedures immediately.", "Trained emergency responder"),
            ],
            ["Arrange a follow-up with the assigned qualified support person.", "Review whether the person was able to access the support offered."],
        ),
        "academic_administration": (
            "Treat the report as an academic administration matter unless other scenario evidence indicates a safety concern.",
            "Clarify the requested administrative outcome and avoid promising decisions or deadlines.",
            [
                ("Record the request and facts", "Document the stated course, registration or academic-record concern without adding unsupported assumptions.", "Registrar / Academic Administration Office"),
                ("Refer to the responsible office", "Ask the authorized academic office to verify the record and applicable procedure.", "Registrar / Academic Administration Office"),
                ("Communicate a confirmed next step", "Share only information confirmed by the responsible office.", "Assigned administrative case owner"),
            ],
            ["Follow up through the responsible office's confirmed process.", "Record the verified decision or pending information."],
        ),
        "hostel_facility_management": (
            "Route the reported hostel or facility concern to the responsible facility role.",
            "If an immediate physical hazard is described, keep people away and request authorized safety assessment.",
            [
                ("Document the facility issue", "Record the stated location and condition without speculating about cause.", "Hostel Warden and Facilities / Maintenance responder"),
                ("Request authorized assessment", "Use a verified maintenance or safety channel; do not attempt repairs unless authorized.", "Facilities / Maintenance responder"),
                ("Escalate any immediate hazard", "If injury or active danger is described, use verified emergency procedures.", "Trained emergency responder"),
            ],
            ["Confirm the assigned maintenance or safety owner has reviewed the issue.", "Record the outcome or remaining work confirmed by that owner."],
        ),
        "general_support": (
            "The scenario domain is uncertain and requires qualified human clarification.",
            "Ask the reporting person what happened and whether there is immediate danger, without assuming crisis or safety.",
            [
                ("Clarify the reported concern", "Confirm the setting, affected people and requested help using only facts the person provides.", "Qualified institutional reviewer"),
                ("Assign a domain owner", "Route the clarified concern to an authorized role and verify the applicable local procedure.", "Qualified institutional reviewer"),
                ("Escalate if urgent danger is identified", "Use verified emergency procedures only when the scenario or human review indicates immediate danger.", "Trained emergency responder"),
            ],
            ["Record the qualified review and domain assignment.", "Follow up with the assigned reviewer until the correct process is confirmed."],
        ),
    }
    return guidance.get(profile, guidance["general_support"])


def _build_procedure(
    *,
    scenario_id: str,
    scenario_description: str,
    category: str,
    intake_context: dict[str, Any],
    triage_result: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    missing_information: list[str],
    mode_label: str,
    model_used: str,
) -> dict[str, Any]:
    assessment = intake_context.get("assessment") or {}
    profile = str(assessment.get("domain_profile") or triage_result.get("domain_profile") or "general_support")
    domain = str(assessment.get("primary_domain") or triage_result.get("primary_domain") or category)
    incident = str(assessment.get("incident_type") or triage_result.get("concern_nature") or "Unclassified concern")
    setting = assessment.get("primary_setting") or "Not stated"
    people = assessment.get("affected_people") or ["Not explicitly stated"]
    responder = str(
        assessment.get("recommended_first_responder")
        or triage_result.get("first_responder_role")
        or "Qualified institutional reviewer (confirm locally)"
    )
    first_action, avoid, guidance_steps, follow_up = _domain_guidance(profile)
    if triage_result.get("imminent_danger"):
        first_action = (
            "Involve a qualified human responder immediately using verified local emergency procedures; "
            "automated triage cannot determine safety."
        )

    operational_steps = [
        {
            "step_number": index,
            "responsible_person": responder if index == 1 else role,
            "action": action,
            "instructions": (
                f"Address the reported {incident} in {setting}. {instructions}"
                if index == 1
                else instructions
            ),
            "notify_whom": notify,
            "expected_outcome": "A documented, human-reviewed handoff or next action; no outcome is presumed.",
            "escalation_condition": (
                "Escalate through verified local procedures if immediate danger, injury, continued exposure, "
                "or a material change in the reported facts is identified."
            ),
        }
        for index, (action, instructions, notify) in enumerate(guidance_steps, start=1)
        for role in [notify]
    ]
    description_lower = scenario_description.lower()
    missing_owner = bool(
        re.search(
            r"(?:does not|did not|no|missing|unassigned).{0,50}(?:assign|support person|case owner)",
            description_lower,
        )
    )
    operational_steps.append(
        {
            "step_number": len(operational_steps) + 1,
            "responsible_person": "Qualified human reviewer",
            "action": (
                "Resolve missing case ownership and assign a named support person"
                if missing_owner
                else "Assign a named support person and maintain case ownership"
            ),
            "instructions": "Record the assigned person's confirmed role, review notes, and outstanding actions in the selected scenario case.",
            "notify_whom": responder,
            "expected_outcome": "The case has an accountable human owner and a documented follow-up record.",
            "escalation_condition": "Escalate through verified local procedures if the case remains unowned or new urgent risk is identified.",
        }
    )
    scenario_summary = str(assessment.get("scenario_summary") or scenario_description.strip())
    if "parent" in description_lower or "guardian" in description_lower:
        follow_up.append(
            "Clarify with the affected person and qualified reviewer whether parent/guardian involvement is appropriate under local safeguarding policy."
        )
    if any(term in description_lower for term in ("sleep", "insomnia", "unable to sleep")):
        operational_steps.append(
            {
                "step_number": len(operational_steps) + 1,
                "responsible_person": "Qualified wellbeing professional",
                "action": "Review the reported sleep concern with qualified support",
                "instructions": "Ask what support the person wants and avoid clinical advice or diagnosis.",
                "notify_whom": responder,
                "expected_outcome": "The stated sleep concern is included in human review without assuming a cause.",
                "escalation_condition": "Escalate through verified local procedures if the person reports immediate danger or acute symptoms.",
            }
        )
        follow_up.append(
            "At human follow-up, ask whether the reported sleep concern has changed and whether additional qualified support is wanted."
        )
    supporting_points = [
        f"[{doc.get('doc_id')}] {doc.get('title')} ({doc.get('section_reference')}): {doc.get('text', '')}"
        for doc in retrieved_docs
        if doc.get("is_approved_institutional_sop") is True
    ]
    source_label = (
        "No approved institutional SOP passage was retrieved; recommendations below are general suggestions requiring local confirmation."
        if not supporting_points
        else "Approved institutional passages are listed; confirm applicability with the qualified policy owner."
    )
    return {
        "mode_label": mode_label,
        "model_used": model_used,
        "scenario_understanding": {
            "scenario_id": scenario_id,
            "scenario_category": category,
            "auto_domain": category,
            "primary_domain": domain,
            "incident_type": incident,
            "classification_confidence": assessment.get("classification_confidence", 0.0),
            "classification_uncertain": bool(assessment.get("classification_uncertain", True)),
            "primary_setting": setting,
            "affected_people": people,
            "mentioned_roles": assessment.get("relevant_roles", []),
            "supporting_evidence": assessment.get("supporting_evidence", []),
            "identified_concerns": triage_result.get("identified_concerns", []),
            "secondary_concerns": (intake_context.get("auto_classification") or {}).get(
                "secondary_concerns", assessment.get("secondary_concerns", [])
            ),
            "concern_nature": incident,
            "scenario_summary": scenario_summary,
        },
        "immediate_action": {
            "first_responder": responder,
            "what_to_do": first_action,
            "what_to_avoid": avoid,
            "immediate_support_required": (
                f"Human review by {responder}; local role and contact details must be confirmed."
            ),
        },
        "operational_steps": operational_steps,
        "escalation_and_communication": {
            "escalation_necessary": (
                "Immediate human escalation required by scenario indicators."
                if triage_result.get("imminent_danger")
                else (
                    "Domain-specific human escalation required."
                    if triage_result.get("escalation_required")
                    else "Qualified human review required; no immediate escalation inferred from current evidence."
                )
            ),
            "whom_to_inform": [responder],
            "why_notification_required": (
                f"The reported concern is classified as {domain}; a qualified local role must verify the appropriate response."
            ),
            "emergency_action": (
                "Follow verified local emergency procedures if immediate danger is present; do not rely on this prototype for emergency dispatch."
            ),
        },
        "sop_references": {
            "documents": retrieved_docs,
            "missing_information": missing_information,
            "grounding_status": (
                "Validated"
                if any(doc.get("is_approved_institutional_sop") is True for doc in retrieved_docs)
                else "Not Validated"
            ),
            "source_note": source_label,
        },
        "follow_up_procedure": follow_up,
        "human_review_guidance": (
            f"Qualified human review is mandatory for Scenario {scenario_id}. Confirm role authority, local policy, "
            "and any missing facts before acting or resolving the case."
        ),
        "safety_disclaimer": SAFETY_DISCLAIMER_TEXT,
        "source_supported_information": supporting_points or [
            f"[{doc.get('authority_status', 'Unverified Source')} — not policy validation] "
            f"[{doc.get('doc_id')}] {doc.get('title')} ({doc.get('section_reference')}): {doc.get('text', '')}"
            for doc in retrieved_docs
        ],
        "generated_suggestions": [
            f"[GENERAL SUGGESTION] Step {step['step_number']}: {step['action']} — {step['instructions']}"
            for step in operational_steps
        ],
        "operational_summary": (
            f"[SIMULATED - {mode_label}] Scenario {scenario_id} is assessed as {domain} — {incident}. "
            f"Setting stated: {setting}. First responder recommendation: {responder}. "
            f"{source_label}"
        ),
    }


def generate_operational_summary(
    *,
    scenario_id: str = "SCEN-UNSPECIFIED",
    scenario_description: str,
    category: str,
    intake_context: dict[str, Any] | None = None,
    triage_result: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    missing_information: list[str] | None = None,
    mock_mode: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate an outline from the same shared assessment and retrieval in both modes."""
    context = intake_context or {}
    assessment = context.get("assessment")
    if not isinstance(assessment, dict) or assessment.get("scenario_id") != scenario_id:
        raise LLMServiceError("Response generation requires the matching shared scenario assessment.")
    gaps = list(missing_information or [])
    if mock_mode:
        return _build_procedure(
            scenario_id=scenario_id,
            scenario_description=scenario_description,
            category=category,
            intake_context=context,
            triage_result=triage_result,
            retrieved_docs=retrieved_docs,
            missing_information=gaps,
            mode_label="Mock Mode (Simulated)",
            model_used="shared-assessment-procedure-v1",
        )

    api_key = resolve_groq_api_key()
    if not api_key:
        raise LLMServiceError(
            "GROQ_API_KEY is not configured in environment variables or Streamlit secrets. "
            "Add GROQ_API_KEY to .env or switch back to Mock Mode."
        )
    chosen_model = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    system_prompt = (
        "Draft a concise operational outline using only the supplied shared assessment and retrieved passages. "
        "Do not reclassify the scenario. Never diagnose, declare safety, invent policies, legal claims, contacts, "
        "deadlines, citations, or institutional roles. Distinguish general suggestions from approved SOP instructions. "
        "Require human review. For digital privacy, do not download, copy, or redistribute intimate content and do not "
        "contact the alleged offender. Return JSON with keys operational_summary, immediate_action "
        "(first_responder, what_to_do, what_to_avoid, immediate_support_required), operational_steps "
        "(step_number, responsible_person, action, instructions, notify_whom, expected_outcome, escalation_condition), "
        "escalation_and_communication (escalation_necessary, whom_to_inform, why_notification_required, emergency_action), "
        "follow_up_procedure, human_review_guidance."
    )
    user_prompt = json.dumps(
        {
            "scenario_assessment": assessment,
            "scenario_description": scenario_description,
            "triage": triage_result,
            "retrieved_passages": retrieved_docs,
            "missing_information": gaps,
        },
        ensure_ascii=False,
    )
    try:
        client = Groq(api_key=api_key, timeout=25.0)
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1600,
            response_format={"type": "json_object"},
        )
        content = completion.choices[0].message.content
        parsed = json.loads(content or "")
    except (APIError, json.JSONDecodeError, IndexError, TypeError, ValueError) as exc:
        raise LLMServiceError(
            f"Groq response generation failed or returned invalid JSON: {exc}"
        ) from exc

    required_keys = {
        "operational_summary",
        "immediate_action",
        "operational_steps",
        "escalation_and_communication",
        "follow_up_procedure",
        "human_review_guidance",
    }
    if not isinstance(parsed, dict) or required_keys - parsed.keys():
        raise LLMServiceError("Groq returned an incomplete operational procedure.")
    steps = parsed["operational_steps"]
    if not isinstance(steps, list) or not steps:
        raise LLMServiceError("Groq returned no structured operational steps.")
    for step in steps:
        if not isinstance(step, dict) or any(
            not str(step.get(key, "")).strip()
            for key in (
                "responsible_person",
                "action",
                "instructions",
                "notify_whom",
                "expected_outcome",
                "escalation_condition",
            )
        ):
            raise LLMServiceError("Groq returned an operational step missing required fields.")

    result = _build_procedure(
        scenario_id=scenario_id,
        scenario_description=scenario_description,
        category=category,
        intake_context=context,
        triage_result=triage_result,
        retrieved_docs=retrieved_docs,
        missing_information=gaps,
        mode_label=f"LLM Mode (Groq: {chosen_model})",
        model_used=chosen_model,
    )
    result.update(
        {
            "operational_summary": str(parsed["operational_summary"]),
            "immediate_action": parsed["immediate_action"],
            "operational_steps": steps,
            "escalation_and_communication": parsed["escalation_and_communication"],
            "follow_up_procedure": parsed["follow_up_procedure"],
            "human_review_guidance": str(parsed["human_review_guidance"]),
            "generated_suggestions": [
                f"Step {step['step_number']}: {step['action']} — {step['instructions']}"
                for step in steps
            ],
        }
    )
    return result
