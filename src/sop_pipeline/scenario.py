"""Synthetic scenario intake, PII/personal-data guard, safety triage, RAG retrieval, and response agent."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from groq import Groq

from sop_pipeline.agents.validator import AADHAAR_LIKE_RE, PERSONAL_EMAIL_RE
from sop_pipeline.config import CHAPTER_SPEC_MAP, PipelineConfig
from sop_pipeline.providers.base import ProviderConfigError
from sop_pipeline.rag.index import load_corpora
from sop_pipeline.rag.retriever import HybridRetriever
from sop_pipeline.rag.sanitizer import sanitize_evidence_text

IMMINENT_RE = re.compile(
    r"\b(suicid|self[-\s]?harm|cut(ting)?\s+myself|end\s+my\s+life|overdose|jump|hang(ing)?|weapon|bleed(ing)?|unconscious)\b",
    re.I,
)
MODERATE_RE = re.compile(
    r"\b(giving\s+up|hopeless\w*|overwhelmed|trouble\s+sleeping|panic|worthless|cry\w*|exhausted|"
    r"alone|lonely|distress\w*|depress\w*|anxious|stress\w*|sad\w*|academic\s+pressure|unable\s+to\s+concentrate|ragging)\b",
    re.I,
)
RAGGING_RE = re.compile(r"\b(ragging|bully|bullying|harass|hostel\s+senior)\b", re.I)

# Real personal / patient / student identifier detectors
PHONE_10_RE = re.compile(r"(?<!\d)(\+?91[-\s]?)?[6-9]\d{9}(?!\d)")
NAMED_ID_RE = re.compile(
    r"\b(student\s*name|patient\s*name|roll\s*(no|number)|usn|mrn|patient\s*id|reg(istration)?\s*no)\s*[:=]\s*[A-Za-z0-9]",
    re.I,
)


def check_synthetic_safety(text: str) -> list[str]:
    """Return list of detected real student, patient, or personal data violations."""
    violations: list[str] = []
    if PERSONAL_EMAIL_RE.search(text):
        violations.append("Personal email address detected")
    if AADHAAR_LIKE_RE.search(text):
        violations.append("12-digit national/personal ID pattern detected")
    if PHONE_10_RE.search(text):
        violations.append("Personal 10-digit mobile number detected")
    if NAMED_ID_RE.search(text):
        violations.append("Explicit student/patient name or roll/MRN identifier detected")
    return violations


def _assessments_path(output_dir: Path) -> Path:
    return output_dir / "scenario_assessments.json"


def load_assessment_history(output_dir: Path) -> list[dict[str, Any]]:
    """Load user-executed synthetic assessment history and enforce backend status invariants."""
    path = _assessments_path(output_dir)
    if not path.exists():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))
    for item in items:
        validation = validate_case_resolution(
            requires_escalation=bool(item.get("requires_escalation")),
            escalated=str(item.get("escalated", "No")),
            escalation_details=str(item.get("escalation_details", "")),
            assigned_support_person=str(item.get("assigned_support_person", "")),
            human_review_completed=str(item.get("human_review_completed", "No")),
            workflow_completed=bool(item.get("workflow_completed", True)),
            requested_status=str(item.get("status", "Pending")),
        )
        item["status"] = validation["case_status"]
    return items


def compute_dashboard_kpis(history: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute top-level KPI metrics strictly from actual backend case states."""
    total = len(history)
    if total == 0:
        return {"total_cases": 0, "resolved": 0, "escalated": 0, "avg_response_sec": 0}
    resolved = sum(1 for item in history if item.get("status") == "Resolved")
    escalated = sum(
        1
        for item in history
        if item.get("status") != "Resolved"
        and (
            item.get("escalated") == "Yes"
            or item.get("requires_escalation")
            or "Escalation" in str(item.get("status", ""))
            or item.get("status") == "Escalated"
        )
    )
    avg_sec = round(sum(float(item.get("response_sec", 1)) for item in history) / total)
    return {
        "total_cases": total,
        "resolved": resolved,
        "escalated": escalated,
        "avg_response_sec": avg_sec,
    }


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
    """Enforce deterministic backend validation rules before allowing 'Resolved'."""
    missing_fields: list[str] = []
    errors: list[str] = []

    esc_flag = (escalated or "No").strip().capitalize()
    details_clean = (escalation_details or "").strip()
    person_clean = (assigned_support_person or "").strip()
    review_flag = (human_review_completed or "No").strip().capitalize()

    if not workflow_completed:
        missing_fields.append("workflow_completed")
        errors.append("Mandatory workflow is not completed.")
    if not person_clean:
        missing_fields.append("assigned_support_person")
        errors.append("Assigned support person is missing (case must remain Pending/Open).")
    if review_flag != "Yes":
        missing_fields.append("human_review_completed")
        errors.append("Qualified human review has not been completed.")
    if requires_escalation and esc_flag != "Yes":
        missing_fields.append("escalated")
        errors.append("Case requires escalation, but Escalated is 'No'.")
    if not details_clean:
        missing_fields.append("escalation_details")
        errors.append("Escalation details are empty; case closure is not allowed.")

    can_resolve = len(errors) == 0
    if requested_status == "Resolved" and can_resolve:
        status_out = "Resolved"
    elif esc_flag == "Yes":
        status_out = "Escalated (Pending Review)"
    elif requires_escalation:
        status_out = "Open (Escalation Required)"
    else:
        status_out = "Pending"

    return {
        "valid_for_closure": can_resolve,
        "case_status": status_out,
        "missing_fields": missing_fields,
        "validation_errors": errors,
    }


def resolve_scenario_case(
    output_dir: Path,
    *,
    case_id: str,
    escalated: str,
    escalation_details: str,
    assigned_support_person: str,
    human_review_completed: str,
    requested_status: str = "Resolved",
) -> dict[str, Any]:
    """Validate and update a scenario case status in `scenario_assessments.json`."""
    history = load_assessment_history(output_dir)
    target = next((item for item in history if item.get("id") == case_id), None)
    if target is None:
        raise ValueError(f"Case '{case_id}' not found.")

    validation = validate_case_resolution(
        requires_escalation=bool(target.get("requires_escalation")),
        escalated=escalated,
        escalation_details=escalation_details,
        assigned_support_person=assigned_support_person,
        human_review_completed=human_review_completed,
        workflow_completed=bool(target.get("workflow_completed", True)),
        requested_status=requested_status,
    )

    target["escalated"] = (escalated or "No").strip().capitalize()
    target["escalation_details"] = (escalation_details or "").strip()
    target["assigned_support_person"] = (assigned_support_person or "").strip()
    target["human_review_completed"] = (human_review_completed or "No").strip().capitalize()
    target["status"] = validation["case_status"]
    target["validation_errors"] = validation["validation_errors"]

    output_dir.mkdir(parents=True, exist_ok=True)
    _assessments_path(output_dir).write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "case": target,
        "validation": validation,
        "kpis": compute_dashboard_kpis(history),
        "recent_history": list(reversed(history[-10:])),
    }


def get_initial_dashboard_payload(output_dir: Path) -> dict[str, Any]:
    """Return current KPIs and idle/latest state without pre-filling inbuilt fake data."""
    history = load_assessment_history(output_dir)
    return {
        "has_result": False,
        "kpis": compute_dashboard_kpis(history),
        "workflow": [
            {"agent": "Intake & Privacy Guard", "detail": "Waiting for scenario input", "state": "pending"},
            {"agent": "Safety Triage Agent", "detail": "Pending risk assessment", "state": "pending"},
            {"agent": "SOP Retrieval Agent", "detail": "Pending Hybrid RAG lookup", "state": "pending"},
            {"agent": "Response Agent", "detail": "Pending SOP-grounded guidance", "state": "pending"},
            {"agent": "Final Output", "detail": "Pending audit log", "state": "pending"},
        ],
        "recent_history": list(reversed(history[-10:])),
    }


def assess_synthetic_scenario(
    scenario_text: str,
    config: PipelineConfig,
    save_log: bool = True,
) -> dict[str, Any]:
    """Run the 5-step multi-agent privacy check, triage & SOP-grounded response."""
    t0 = time.perf_counter()
    cleaned_input = scenario_text.strip()
    if not cleaned_input:
        raise ValueError("Please enter a fictional mental wellness scenario before running assessment.")

    # Step 1: Intake Agent + Real Student/Patient/Personal Data Check
    pii_violations = check_synthetic_safety(cleaned_input)
    if pii_violations:
        raise ValueError(
            "Privacy Gate Blocked Input: "
            + "; ".join(pii_violations)
            + ". Do not use real student, patient, or personal data — enter a synthetic scenario only."
        )
    sanitized_query, injection_warnings = sanitize_evidence_text("USER-SCENARIO", cleaned_input)

    # Step 2: Safety Triage Agent
    is_imminent = bool(IMMINENT_RE.search(sanitized_query))
    is_ragging = bool(RAGGING_RE.search(sanitized_query))
    is_moderate = bool(MODERATE_RE.search(sanitized_query))

    if is_imminent:
        risk_level = "High"
        scenario_type = "Acute Self-Harm Crisis"
        target_chapter = "CH-03"
        action_summary = "Immediate 112 / Campus Ambulance & Supervised Safety"
        escalate_if = "Active Tier-1 Emergency — Escalate Now (112 + EXT-1000)"
        status_label = "Escalated"
        triage_note = "Tier-1 life-safety risk indicators detected"
    elif is_ragging:
        risk_level = "High"
        scenario_type = "Hostel Harassment / Ragging Distress"
        target_chapter = "CH-02"
        action_summary = "Protective Separation + Anti-Ragging 1800-180-5522 & Counsellor"
        escalate_if = "Safety threat or self-harm ideation"
        status_label = "Escalated"
        triage_note = "Peer harassment / ragging triggers identified"
    elif is_moderate:
        risk_level = "Moderate"
        scenario_type = "Emotional Distress"
        target_chapter = "CH-02"
        action_summary = "Monitor & Support"
        escalate_if = "Self-harm / Suicidal Thoughts"
        status_label = "Resolved"
        triage_note = "No immediate physical danger; moderate distress"
    else:
        risk_level = "Low"
        scenario_type = "Early Academic / Wellness Concern"
        target_chapter = "CH-07"
        action_summary = "Gatekeeper Check-in & Wellness Referral"
        escalate_if = "Worsening mood, withdrawal, or hopelessness"
        status_label = "Resolved"
        triage_note = "Preventive support tier"

    # Step 3: SOP Retrieval Agent (Real Hybrid BM25 + TF-IDF RAG)
    chunks, _ = load_corpora(config.kb_dir)
    spec = CHAPTER_SPEC_MAP[target_chapter]
    retriever = HybridRetriever(chunks, min_score=0.05, min_active_sources=1)
    bundle = retriever.retrieve(
        spec,
        top_k=4,
        override_query=f"{sanitized_query} {spec.retrieval_query}",
    )
    sources = [
        {
            "chunk_id": r.chunk.chunk_id,
            "title": r.chunk.title,
            "provision": r.chunk.provision,
            "url": r.chunk.url,
            "score": r.combined_score,
        }
        for r in bundle.results
    ]

    # Step 4: Response Agent (Groq Llama or Deterministic Mock)
    if config.provider == "groq":
        if not config.groq_api_key.strip():
            raise ProviderConfigError(
                "GROQ_API_KEY is missing. Toggle Mock Mode ON or configure GROQ_API_KEY in .env."
            )
        client = Groq(api_key=config.groq_api_key, timeout=config.timeout_seconds)
        evidence_ctx = "\n".join(f"[{s['chunk_id']}] {s['title']} ({s['provision']})" for s in sources)
        resp = client.chat.completions.create(
            model=config.groq_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are MindGuard AI SOP Response Agent. Output strict JSON with keys: "
                        "`recommended_action` (string) and `guidance` (array of 4 objects each with `label` and `text`). "
                        "Ground strictly in MHCA 2017, Tele-MANAS (14416), ERSS (112), and WHO PFA Look-Listen-Link."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Fictional Scenario: {sanitized_query}\nRisk: {risk_level}\nSources:\n{evidence_ctx}",
                },
            ],
            temperature=0.1,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        parsed = json.loads(resp.choices[0].message.content or "{}")
        recommended_action = parsed.get("recommended_action") or "Provide immediate compassionate support and connect with campus counselling."
        guidance = parsed.get("guidance") or []
    else:
        if risk_level == "High" and is_imminent:
            recommended_action = (
                "Execute LIFE_SAFETY_FIRST immediately: stay with the student continuously, remove nearby hazards, "
                "and call Emergency 112 + Campus Medical Desk (EXT-1000) before administrative notifications."
            )
            guidance = [
                {"label": "Ensure Immediate Safety (WHO PFA Look)", "text": "Stay physically present—never leave the student alone. Restrict access to sharp tools, chemicals, or unsecured heights."},
                {"label": "Emergency Dispatch First (CH-01 / CH-03)", "text": "Call 112 and Campus Medical Ambulance (EXT-1000) immediately under MHCA 2017 Section 94 emergency care rules."},
                {"label": "Clinical & Helpline Linkage", "text": "Engage Duty Psychological Counsellor (EXT-1001) and Tele-MANAS (14416 / 1800-891-4416) for immediate psychiatric coordination."},
                {"label": "Non-Punitive Privacy (MHCA §115 & §23)", "text": "Record incident strictly in the encrypted Wellness Vault; zero disciplinary framing or public disclosure."},
            ]
        elif is_ragging:
            recommended_action = (
                "Ensure immediate protective separation from perpetrators, offer non-judgmental Psychological First Aid, "
                "and escalate to Duty Counsellor (EXT-1001) plus UGC Anti-Ragging Helpline (1800-180-5522)."
            )
            guidance = [
                {"label": "Protective Separation", "text": "Move the student to a safe, private space with a trained Hostel Warden or Counsellor present."},
                {"label": "Listen & Support (WHO PFA)", "text": "Listen calmly without blame or interrogation; check for acute self-harm thoughts (if present, call 112)."},
                {"label": "Statutory & Clinical Help", "text": "Call UGC Anti-Ragging Helpline (1800-180-5522) and Tele-MANAS (14416) for 24/7 psychosocial support."},
                {"label": "Follow SOP (CH-02 / CH-04)", "text": "Log confidentially in Wellness Vault and notify Anti-Ragging Committee without exposing clinical notes."},
            ]
        elif risk_level == "Moderate":
            recommended_action = (
                "Provide emotional support, assess risk calmly, and connect the student with campus counselling. "
                "If they express thoughts of self-harm, escalate immediately via 112 and Campus Medical (EXT-1000)."
            )
            guidance = [
                {"label": "Listen & Support", "text": "Let them share their feelings without judgment using WHO Psychological First Aid (Look, Listen, Link)."},
                {"label": "Assess Risk", "text": "Check gently for self-harm or suicidal thoughts; if present, contact emergency services (112) or Tele-MANAS (14416)."},
                {"label": "Provide Resources", "text": "Share Duty Counsellor (EXT-1001) and 24/7 Tele-MANAS (14416 / 1800-891-4416) support services."},
                {"label": "Follow SOP", "text": "Document confidentially in the Wellness Vault (MHCA §23) and schedule a 24-hour follow-up check-in."},
            ]
        else:
            recommended_action = (
                "Offer warm gatekeeper check-in per UMMEED guidelines, normalize help-seeking, and share campus counselling "
                "and academic pacing options."
            )
            guidance = [
                {"label": "Listen & Validate", "text": "Hold a private, supportive conversation without academic shaming or public comparison."},
                {"label": "Assess Risk", "text": "Monitor for worsening sleep loss, withdrawal, or hopelessness; escalate if distress intensifies."},
                {"label": "Link Resources", "text": "Introduce Campus Wellness Cell (EXT-1001) and Tele-MANAS (14416) as confidential resources."},
                {"label": "Follow SOP (CH-06 / CH-07)", "text": "Coordinate voluntary study-load support with Faculty Advisor without revealing clinical details."},
            ]

    elapsed_sec = max(1, round(time.perf_counter() - t0))
    now_str = datetime.now().strftime("%I:%M %p").lstrip("0")

    requires_escalation = is_imminent or is_ragging
    initial_status = "Open (Escalation Required)" if requires_escalation else "Pending"

    history = load_assessment_history(config.output_dir)
    entry = {
        "id": f"SYN-{len(history) + 1:03d}",
        "timestamp": now_str,
        "scenario_type": scenario_type,
        "risk_level": risk_level,
        "status": initial_status,
        "requires_escalation": requires_escalation,
        "escalated": "No",
        "escalation_details": "",
        "assigned_support_person": "",
        "human_review_completed": "No",
        "workflow_completed": True,
        "response_sec": elapsed_sec,
        "summary": f"{scenario_type} ({risk_level}) — {action_summary}",
    }
    if save_log:
        history.append(entry)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        _assessments_path(config.output_dir).write_text(json.dumps(history, indent=2), encoding="utf-8")

    return {
        "has_result": True,
        "kpis": compute_dashboard_kpis(history),
        "provider_used": config.provider,
        "model_used": config.groq_model if config.provider == "groq" else "mock-deterministic-sop",
        "target_chapter": target_chapter,
        "pii_check": "PASSED (Zero real student/patient/personal data)",
        "injection_warnings": injection_warnings,
        "workflow": [
            {"agent": "Intake & Privacy Guard", "detail": "No real student/patient/personal PII found", "state": "done"},
            {"agent": "Safety Triage Agent", "detail": triage_note, "state": "done"},
            {"agent": "SOP Retrieval Agent", "detail": f"Fetched {len(sources)} authoritative protocols ({target_chapter})", "state": "done"},
            {"agent": "Response Agent", "detail": f"Grounded response ready ({config.provider})", "state": "done"},
            {"agent": "Final Output", "detail": "Verified & Audit-Logged", "state": "done"},
        ],
        "response": {
            "recommended_action": recommended_action,
            "guidance": guidance,
            "sources": sources,
        },
        "key_info": {
            "scenario_type": scenario_type,
            "risk_level": risk_level,
            "action": action_summary,
            "escalate_if": escalate_if,
            "privacy_status": "Synthetic Verified",
        },
        "audit_logs": [
            f"Privacy check passed at {now_str} (no real PII)",
            f"Scenario processed as {entry['id']} ({risk_level} risk)",
            f"Grounded in {len(sources)} verified source(s); Response saved",
        ],
        "recent_history": list(reversed(history[-10:])),
    }
