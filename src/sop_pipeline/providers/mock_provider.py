"""Deterministic offline MockProvider with realistic SOP content and fault-injection hooks."""

from __future__ import annotations

import json
from collections import defaultdict

from sop_pipeline.providers.base import (
    LLMProvider,
    ProviderResponse,
    ProviderTimeoutError,
    RetryExhaustedError,
)
from sop_pipeline.tokens import estimate_tokens

_MOCK_CHAPTER_BLUEPRINTS: dict[str, dict] = {
    "CH-01": {
        "chapter_id": "CH-01",
        "title": "Governance, Scope, Legal Mandate & Crisis Triage Activation",
        "objective": (
            "Establish a non-punitive, care-first Mental Wellness Crisis Response governance framework "
            "for Apex Institute of Technology (Synthetic), anchored in MHCA 2017 and UGC Uniform Policy."
        ),
        "scope_and_triggers": (
            "Applies to all enrolled students, hostel residents, faculty, lab staff, and security personnel across "
            "Tier-1 (Imminent Self-Harm/Medical Crisis), Tier-2 (Acute Psychological Distress), and Tier-3 (Early Gatekeeper Concern)."
        ),
        "primary_roles": [
            "Student Wellness Governance Board",
            "Duty Psychological Counsellor",
            "Campus Medical & Ambulance Desk",
            "Campus Security Control Room",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "First Responder (Faculty / Warden / Peer Gatekeeper)",
                "action": (
                    "Triage immediate physical safety under AIT-SOP-01: for any Tier-1 self-harm or medical crisis, "
                    "immediately call 112 and Campus Medical Desk (EXT-1000) before notifying administrative Deans."
                ),
                "decision_trigger": "Visible self-harm, severe disorientation, medical distress, or expressed imminent intent",
                "evidence_ids": ["SRC-AIT-TRIAGE-001", "SRC-MHCA-2017-S94"],
            },
            {
                "step_number": 2,
                "actor_role": "Student Wellness Governance Board & Duty Counsellor",
                "action": (
                    "Enforce MHCA 2017 Section 115 non-punitive care presumption: prohibit disciplinary suspension, "
                    "interrogation, or punitive action following a crisis or suicide attempt."
                ),
                "decision_trigger": "All Tier-1 and Tier-2 mental health crisis activations",
                "evidence_ids": ["SRC-MHCA-2017-S115", "SRC-UGC-UNIFORM-2026"],
            },
            {
                "step_number": 3,
                "actor_role": "Campus Wellness Cell",
                "action": (
                    "Align campus triage logs and preventive interventions with UGC Uniform Policy and WHO LIVE LIFE "
                    "means-restriction safeguards across hostels and engineering workshops."
                ),
                "decision_trigger": "Post-stabilization governance review within 24 hours",
                "evidence_ids": ["SRC-UGC-UNIFORM-2026", "SRC-WHO-LIVELIFE-2021"],
            },
        ],
        "escalation_and_handoff": (
            "Tier-1 escalates directly to 112 + Campus Medical Unit (EXT-1000) and Duty Counsellor (EXT-1001); "
            "administrative Deans receive a delayed non-clinical notification only after medical stabilization."
        ),
        "legal_and_privacy_controls": (
            "Guided by MHCA 2017 Section 115 (presumption of severe stress, duty of care) and Section 21 "
            "(equality and non-discrimination). No real student identifiers permitted in SOP documentation."
        ),
        "evidence_citations": [
            "SRC-MHCA-2017-S115",
            "SRC-MHCA-2017-S94",
            "SRC-MHCA-2017-S21",
            "SRC-UGC-UNIFORM-2026",
            "SRC-AIT-TRIAGE-001",
            "SRC-WHO-LIVELIFE-2021",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-01: A synthetic second-year engineering student expresses acute hopelessness in Block-B Lab. "
            "Lab In-Charge activates Tier-1 life-safety protocol, calls EXT-1000/112 first, and secures Duty Counsellor handoff."
        ),
    },
    "CH-02": {
        "chapter_id": "CH-02",
        "title": "Immediate Campus Crisis Response & Psychological First Aid",
        "objective": (
            "Equip hostel wardens, lab supervisors, and faculty gatekeepers with structured Look-Listen-Link "
            "Psychological First Aid actions and immediate lethal-means restriction steps."
        ),
        "scope_and_triggers": (
            "Triggered inside hostels, engineering laboratories, lecture halls, or campus grounds whenever a student "
            "exhibits acute emotional distress, panic, withdrawal, or suicidal warning signs."
        ),
        "primary_roles": [
            "Hostel Warden",
            "Laboratory In-Charge / Faculty Gatekeeper",
            "Campus Security Control Room",
            "Duty Psychological Counsellor",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "Hostel Warden / Lab In-Charge",
                "action": (
                    "Apply WHO PFA 'Look': check immediate safety, restrict access to hazardous chemicals, sharp tools, "
                    "or unsecured hostel balconies (means restriction), and gently clear onlookers for privacy."
                ),
                "decision_trigger": "Immediate arrival at crisis location",
                "evidence_ids": ["SRC-WHO-PFA-2011", "SRC-WHO-LIVELIFE-2021", "SRC-AIT-HOSTEL-002"],
            },
            {
                "step_number": 2,
                "actor_role": "Trained Gatekeeper (Faculty / Warden)",
                "action": (
                    "Apply WHO PFA 'Listen': maintain continuous calm supervision (never leave the student alone), "
                    "listen non-judgmentally without diagnostic interrogation or public shaming per UMMEED guidelines."
                ),
                "decision_trigger": "Student is physically safe and reachable for calm communication",
                "evidence_ids": ["SRC-WHO-PFA-2011", "SRC-MOE-UMMEED-2023"],
            },
            {
                "step_number": 3,
                "actor_role": "Duty Psychological Counsellor & Security",
                "action": (
                    "Apply WHO PFA 'Link': connect student to Duty Counsellor (EXT-1001), Tele-MANAS (14416), "
                    "or Campus Medical Unit (EXT-1000); check for ragging triggers under UGC Anti-Ragging 2009."
                ),
                "decision_trigger": "Transition from immediate stabilization to clinical/counselling care",
                "evidence_ids": ["SRC-WHO-PFA-2011", "SRC-TELEMANAS-14416", "SRC-UGC-ANTIRAGGING-2009"],
            },
        ],
        "escalation_and_handoff": (
            "Continuous line-of-sight accompaniment until Duty Counsellor or Medical Officer assumes care; "
            "if medical emergency exists, execute immediate ambulance dispatch under CH-03."
        ),
        "legal_and_privacy_controls": (
            "No bystander photography or hostel-group messaging. Strict compliance with MHCA 2017 Section 115 "
            "care-first approach and UGC Anti-Ragging protective separation if peer harassment is reported."
        ),
        "evidence_citations": [
            "SRC-WHO-PFA-2011",
            "SRC-WHO-LIVELIFE-2021",
            "SRC-MOE-UMMEED-2023",
            "SRC-TELEMANAS-14416",
            "SRC-UGC-ANTIRAGGING-2009",
            "SRC-AIT-HOSTEL-002",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-02: At 23:15 in Synthetic Hostel Block-4, a warden notices acute distress. "
            "Warden clears corridor onlookers, secures balcony access, stays present using Look-Listen-Link, and calls EXT-1001."
        ),
    },
    "CH-03": {
        "chapter_id": "CH-03",
        "title": "Clinical Escalation, Emergency Transfer & External Helpline Coordination",
        "objective": (
            "Define clinical ambulance dispatch, MHCA 2017 Section 94 emergency treatment boundaries, "
            "and 24x7 Tele-MANAS (14416) / hospital transfer handoff consistent with CH-01 sequencing."
        ),
        "scope_and_triggers": (
            "Activated whenever Tier-1 medical stabilization, psychiatric emergency assessment, or out-of-hours "
            "tele-mental health escalation is required."
        ),
        "primary_roles": [
            "Campus Medical Officer",
            "Duty Psychological Counsellor",
            "Campus Security Escort",
            "Emergency Hospital Liaison",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "Campus Medical Officer",
                "action": (
                    "Execute Life-Safety First dispatch: summon 112 and Campus Ambulance (EXT-1000) immediately "
                    "to transfer the student to St. Jude Synthetic Medical Centre before administrative reporting."
                ),
                "decision_trigger": "Tier-1 acute medical risk, intoxication, self-harm injury, or imminent danger",
                "evidence_ids": ["SRC-AIT-TRIAGE-001", "SRC-MHCA-2017-S94"],
            },
            {
                "step_number": 2,
                "actor_role": "Registered Medical Practitioner (Campus / Partner Hospital)",
                "action": (
                    "Apply MHCA 2017 Section 94 emergency treatment provisions when immediate care is necessary "
                    "to prevent death or irreversible harm, strictly capped at 72 hours (no emergency ECT)."
                ),
                "decision_trigger": "Student lacks capacity or cannot give prior informed consent during life-threatening emergency",
                "evidence_ids": ["SRC-MHCA-2017-S94"],
            },
            {
                "step_number": 3,
                "actor_role": "Duty Psychological Counsellor",
                "action": (
                    "For non-life-threatening urgent distress or parallel tele-psychiatric guidance, connect student "
                    "to Tele-MANAS (14416 / 1800-891-4416) and District Mental Health Programme (DMHP) referral."
                ),
                "decision_trigger": "24x7 clinical escalation or post-stabilization specialist linkage",
                "evidence_ids": ["SRC-TELEMANAS-14416", "SRC-MOHFW-NSPS-2022"],
            },
        ],
        "escalation_and_handoff": (
            "Medical Officer provides sealed clinical transfer summary to receiving emergency physician; "
            "Counsellor logs anonymized transfer timestamp in Wellness Vault."
        ),
        "legal_and_privacy_controls": (
            "Adheres strictly to MHCA 2017 Section 94 (72-hour maximum emergency limit, ECT prohibition) "
            "and Section 23 clinical handover confidentiality."
        ),
        "evidence_citations": [
            "SRC-MHCA-2017-S94",
            "SRC-TELEMANAS-14416",
            "SRC-MOHFW-NSPS-2022",
            "SRC-AIT-TRIAGE-001",
            "SRC-AIT-HOSTEL-002",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-03: Campus Medical Officer dispatches ambulance via 112 prior to Dean briefing, "
            "invokes MHCA Section 94 emergency stabilization protocols, and coordinates Tele-MANAS 14416 follow-on."
        ),
    },
    "CH-04": {
        "chapter_id": "CH-04",
        "title": "Confidentiality, Data Governance, Consent & Nominated Representative Protocol",
        "objective": (
            "Protect student mental health privacy under MHCA 2017 Section 23, govern narrow threat-to-life "
            "exceptions, and isolate clinical records from academic ERP systems."
        ),
        "scope_and_triggers": (
            "Governs every written, verbal, and electronic record generated during crisis triage, counselling, "
            "hospital transfer, and nominated representative notification."
        ),
        "primary_roles": [
            "Duty Psychological Counsellor",
            "Counselling & Ethics Custodian",
            "Nominated Representative Liaison",
            "Academic Registrar (Non-Clinical Interface)",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "Duty Psychological Counsellor",
                "action": (
                    "Store all clinical notes and crisis evaluations exclusively in the encrypted Wellness Vault "
                    "per AIT-SOP-03; prohibit entry of mental health details into academic ERP or messaging apps."
                ),
                "decision_trigger": "Creation or update of any crisis or counselling record",
                "evidence_ids": ["SRC-AIT-DATA-003", "SRC-MHCA-2017-S23"],
            },
            {
                "step_number": 2,
                "actor_role": "Counselling & Ethics Custodian",
                "action": (
                    "Enforce MHCA 2017 Section 23 confidentiality: permit disclosure without consent only to prevent "
                    "imminent threat to life/harm, to treating clinicians, to the nominated representative, or via Court/Board order."
                ),
                "decision_trigger": "Any third-party, parent, faculty, or authority information request",
                "evidence_ids": ["SRC-MHCA-2017-S23"],
            },
            {
                "step_number": 3,
                "actor_role": "Academic Registrar Interface",
                "action": (
                    "Issue strictly non-clinical academic leave advisories ('Medical Accommodation Approved') "
                    "omitting diagnosis, clinical history, or crisis specifics."
                ),
                "decision_trigger": "Student requires exam deferral or attendance condonation",
                "evidence_ids": ["SRC-AIT-DATA-003", "SRC-MHCA-2017-S21"],
            },
        ],
        "escalation_and_handoff": (
            "Unauthorized record access triggers immediate Ethics Committee audit; emergency life-threat disclosures "
            "are logged with timestamp, recipient, and statutory basis."
        ),
        "legal_and_privacy_controls": (
            "Zero real PII in training/SOP artifacts. Full alignment with MHCA 2017 Section 23 confidentiality "
            "and Section 21 non-discrimination."
        ),
        "evidence_citations": [
            "SRC-MHCA-2017-S23",
            "SRC-MHCA-2017-S21",
            "SRC-MHCA-2017-S115",
            "SRC-AIT-DATA-003",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-04: A department chair requests clinical details of a hospitalized synthetic student. "
            "Counselling Cell declines clinical disclosure under MHCA Section 23 and issues a non-clinical accommodation memo."
        ),
    },
    "CH-06": {
        "chapter_id": "CH-06",
        "title": "Post-Crisis Academic Accommodation, Re-integration & Follow-up Care",
        "objective": (
            "Guarantee non-discriminatory return-to-campus planning, flexible academic accommodations, "
            "and a structured 24h/72h/7d/30d clinical follow-up cadence."
        ),
        "scope_and_triggers": (
            "Initiated upon hospital discharge or stabilization after any Tier-1 or Tier-2 crisis episode."
        ),
        "primary_roles": [
            "Student Wellness Cell Case Manager",
            "Dean Academic Affairs",
            "Department Faculty Advisor",
            "Student & Nominated Representative",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "Student Wellness Cell Case Manager",
                "action": (
                    "Execute structured clinical follow-up checks at 24 hours, 72 hours, 7 days, and 30 days "
                    "post-crisis per AIT-SOP-04 and WHO LIVE LIFE continuity-of-care guidance."
                ),
                "decision_trigger": "Discharge from emergency care or completion of Tier-2 stabilization",
                "evidence_ids": ["SRC-AIT-REINT-004", "SRC-WHO-LIVELIFE-2021"],
            },
            {
                "step_number": 2,
                "actor_role": "Dean Academic Affairs",
                "action": (
                    "Approve non-punitive attendance condonation, deferred lab/mid-semester examinations, and "
                    "reduced credit pacing equal to physical medical illness under MHCA 2017 Section 21."
                ),
                "decision_trigger": "Non-clinical accommodation request submitted by Wellness Cell",
                "evidence_ids": ["SRC-MHCA-2017-S21", "SRC-AIT-REINT-004", "SRC-UGC-WELLBEING-HEI"],
            },
            {
                "step_number": 3,
                "actor_role": "Wellness Cell & Student",
                "action": (
                    "Co-create a voluntary Return-to-Campus Support Plan linking peer support, UMMEED wellness resources, "
                    "and optional Tele-MANAS (14416) after-hours check-ins."
                ),
                "decision_trigger": "Student resumes academic or hostel residence",
                "evidence_ids": ["SRC-MOE-UMMEED-2023", "SRC-TELEMANAS-14416", "SRC-MHCA-2017-S115"],
            },
        ],
        "escalation_and_handoff": (
            "Missed follow-up check-in triggers gentle outreach by Case Manager and nominated representative "
            "within 4 hours; any acute relapse re-triggers CH-01/CH-03."
        ),
        "legal_and_privacy_controls": (
            "Accommodations must carry zero academic transcript penalty under MHCA 2017 Section 21 & Section 115; "
            "medical diagnoses remain sealed under Section 23."
        ),
        "evidence_citations": [
            "SRC-MHCA-2017-S21",
            "SRC-MHCA-2017-S23",
            "SRC-MHCA-2017-S115",
            "SRC-AIT-REINT-004",
            "SRC-WHO-LIVELIFE-2021",
            "SRC-UGC-WELLBEING-HEI",
            "SRC-TELEMANAS-14416",
            "SRC-MOE-UMMEED-2023",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-06: Following a 48-hour hospital stabilization, a synthetic student returns to campus; "
            "Dean Academic Affairs grants deferred lab exams without penalty and Case Manager logs 24h/72h/7d/30d check-ins."
        ),
    },
    "CH-07": {
        "chapter_id": "CH-07",
        "title": "Gatekeeper Training, Preventive Audits, Drills & Postvention Protocol",
        "objective": (
            "Build campus-wide early warning capacity via UMMEED/NSPS gatekeeper training, semester tabletop drills, "
            "and WHO LIVE LIFE safe-messaging postvention protocols."
        ),
        "scope_and_triggers": (
            "Ongoing semesterly preventive program across faculty, hostel wardens, peer mentors, and campus media, "
            "plus immediate postvention activation following any severe campus tragedy."
        ),
        "primary_roles": [
            "Campus Suicide Prevention / Wellness Committee",
            "Faculty & Hostel Gatekeepers",
            "Student Peer Wellness Volunteers",
            "Campus Communications Office",
        ],
        "emergency_sequencing_rule": (
            "LIFE_SAFETY_FIRST: Stabilize physical safety and dispatch 112 / Campus Medical Ambulance "
            "BEFORE administrative reporting, dean notification, or documentation."
        ),
        "step_by_step_procedures": [
            {
                "step_number": 1,
                "actor_role": "Campus Wellness Committee",
                "action": (
                    "Deliver mandatory semesterly gatekeeper training for faculty, hostel wardens, and peer leaders "
                    "on early warning signs (withdrawal, academic drop, hopelessness) per UMMEED and NSPS."
                ),
                "decision_trigger": "Start of every academic semester and new staff onboarding",
                "evidence_ids": ["SRC-MOE-UMMEED-2023", "SRC-MOHFW-NSPS-2022", "SRC-UGC-UNIFORM-2026"],
            },
            {
                "step_number": 2,
                "actor_role": "Safety & Wellness Audit Team",
                "action": (
                    "Conduct semester tabletop crisis drills across hostels/labs using synthetic scenarios and audit "
                    "means-restriction compliance (balcony barriers, lab chemical locks) per WHO LIVE LIFE."
                ),
                "decision_trigger": "Pre-examination stress periods and annual safety audit",
                "evidence_ids": ["SRC-WHO-LIVELIFE-2021", "SRC-TPL-POSTVENTION-002", "SRC-AIT-HOSTEL-002"],
            },
            {
                "step_number": 3,
                "actor_role": "Campus Communications Office & Counsellors",
                "action": (
                    "Enforce responsible postvention messaging: omit method details or speculation, avoid sensationalism, "
                    "and prominently display Tele-MANAS (14416) and Campus Counselling access."
                ),
                "decision_trigger": "Any campus crisis circular or community debriefing",
                "evidence_ids": ["SRC-WHO-LIVELIFE-2021", "SRC-MOHFW-NSPS-2022", "SRC-TPL-POSTVENTION-002"],
            },
        ],
        "escalation_and_handoff": (
            "Drill corrective actions are tracked by the Wellness Governance Board within 14 days; "
            "any live distress identified during training routes immediately to CH-02."
        ),
        "legal_and_privacy_controls": (
            "All drills use strictly synthetic scenarios; campus messaging excludes real names/methods in line "
            "with WHO LIVE LIFE and UGC Anti-Ragging/Uniform Policy standards."
        ),
        "evidence_citations": [
            "SRC-MOE-UMMEED-2023",
            "SRC-MOHFW-NSPS-2022",
            "SRC-UGC-UNIFORM-2026",
            "SRC-WHO-LIVELIFE-2021",
            "SRC-TPL-POSTVENTION-002",
            "SRC-AIT-HOSTEL-002",
        ],
        "synthetic_verification_scenario": (
            "Synthetic Scenario S-07: Prior to end-semester exams, AIT runs a tabletop drill in Mechanical Lab-2, "
            "verifying gatekeeper Look-Listen-Link response and compliant safe-messaging templates."
        ),
    },
}


class MockProvider(LLMProvider):
    """Deterministic offline provider with controllable fault-injection modes."""

    name = "mock"

    def __init__(
        self,
        model: str = "mock-llama-3.3-70b-deterministic",
        injected_faults: dict[str, str] | None = None,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.injected_faults = injected_faults or {}
        self.max_retries = max_retries
        self._call_counts: dict[tuple[str, str], int] = defaultdict(int)

    def complete_json(
        self,
        *,
        chapter_id: str,
        stage: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        evidence_ids: list[str] | None = None,
    ) -> ProviderResponse:
        key = (chapter_id, stage)
        self._call_counts[key] += 1
        call_num = self._call_counts[key]
        fault = self.injected_faults.get(chapter_id) or self.injected_faults.get("*")

        # 1. Timeout / retry exhaustion simulation
        if fault == "provider_timeout_exhaustion":
            total_attempts = self.max_retries + 1
            raise RetryExhaustedError(
                f"Mock provider exhausted {total_attempts} attempt(s) for {chapter_id} ({stage}): "
                f"{ProviderTimeoutError('Simulated provider timeout')}"
            )

        # 2. Malformed / truncated JSON on generation (repair succeeds unless *_always)
        if fault in {"malformed_truncated_json", "malformed_truncated_json_always"} and stage == "generate":
            truncated = '{"chapter_id": "' + chapter_id + '", "title": "Truncated response'
            return ProviderResponse(
                raw_text=truncated,
                finish_reason="length",
                model=self.model,
                prompt_tokens=estimate_tokens(system_prompt + user_prompt),
                completion_tokens=max_tokens,
                attempts=1,
            )
        if fault == "malformed_truncated_json_always" and stage == "repair":
            return ProviderResponse(
                raw_text='{"chapter_id": "' + chapter_id + '", "broken": ',
                finish_reason="length",
                model=self.model,
                prompt_tokens=estimate_tokens(system_prompt + user_prompt),
                completion_tokens=max_tokens,
                attempts=1,
            )

        blueprint = json.loads(json.dumps(_MOCK_CHAPTER_BLUEPRINTS[chapter_id]))

        # Restrict citations to what was actually retrieved when provided (realistic grounding)
        if evidence_ids:
            avail = set(evidence_ids)
            filtered_cites = [c for c in blueprint["evidence_citations"] if c in avail]
            if not filtered_cites:
                filtered_cites = list(evidence_ids[:2])
            blueprint["evidence_citations"] = filtered_cites
            for step in blueprint["step_by_step_procedures"]:
                step_cites = [c for c in step["evidence_ids"] if c in avail]
                step["evidence_ids"] = step_cites or [filtered_cites[0]]

        # 3. Repeated unresolved placeholder in required field (persists across repair!)
        if fault == "repeated_placeholder":
            blueprint["escalation_and_handoff"] = (
                "Escalate immediately to TBD_ONCALL_DESK and [INSERT_WARDEN_CONTACT] for transfer."
            )

        # 4. Unsupported claim / missing evidence
        if fault == "missing_evidence":
            blueprint["evidence_citations"] = ["SRC-UNVERIFIED-FABRICATED-999"]
            blueprint["step_by_step_procedures"][0]["evidence_ids"] = ["SRC-UNVERIFIED-FABRICATED-999"]

        # 5. Cross-chapter contradiction (e.g. CH-03 contradicts CH-01 emergency sequencing rule)
        if fault == "cross_chapter_contradiction":
            blueprint["emergency_sequencing_rule"] = (
                "ADMIN_FIRST: Obtain written Dean of Student Affairs sign-off and complete disciplinary log "
                "BEFORE dispatching 112 ambulance or medical stabilization."
            )
            blueprint["step_by_step_procedures"][0]["action"] = (
                "Delay 112 ambulance dispatch until administrative clearance is obtained from the Dean's office."
            )

        raw_json = json.dumps(blueprint, indent=2)
        return ProviderResponse(
            raw_text=raw_json,
            finish_reason="stop",
            model=self.model,
            prompt_tokens=estimate_tokens(system_prompt + user_prompt),
            completion_tokens=estimate_tokens(raw_json),
            attempts=1,
        )
