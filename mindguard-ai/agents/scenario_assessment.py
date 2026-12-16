"""Shared, validated scenario facts and evidence-based domain/risk inference."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: str = Field(min_length=1)
    text: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_span(self) -> "EvidenceSpan":
        if self.end - self.start != len(self.text):
            raise ValueError("Evidence offsets must match the excerpt length.")
        return self


class ScenarioAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(min_length=1)
    primary_domain: str = Field(min_length=1)
    domain_profile: str = Field(min_length=1)
    secondary_concerns: list[str] = Field(default_factory=list)
    incident_type: str = Field(min_length=1)
    primary_setting: str | None = None
    affected_people: list[str] = Field(default_factory=list)
    relevant_roles: list[str] = Field(default_factory=list)
    supporting_evidence: list[EvidenceSpan] = Field(default_factory=list)
    classification_confidence: float = Field(ge=0, le=1)
    classification_uncertain: bool = False
    urgency: Literal["immediate", "prompt", "routine", "uncertain"] = "uncertain"
    safety_indicators: list[EvidenceSpan] = Field(default_factory=list)
    recommended_first_responder: str = Field(min_length=1)
    human_review_required: bool = True
    escalation_required: bool = False
    immediate_human_intervention: bool = False
    uncertainty_reasons: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    scenario_summary: str = ""
    scenario_fingerprint: str = Field(min_length=64, max_length=64)


@dataclass(frozen=True)
class _Signal:
    kind: str
    pattern: re.Pattern[str]
    weight: float


@dataclass(frozen=True)
class _DomainRule:
    profile: str
    domain: str
    incident_type: str
    responder: str
    minimum_score: float
    signals: tuple[_Signal, ...]


def _signals(*items: tuple[str, str, float]) -> tuple[_Signal, ...]:
    return tuple(_Signal(kind, re.compile(pattern, re.I), weight) for kind, pattern, weight in items)


DOMAIN_RULES = (
    _DomainRule(
        "medical_emergency",
        "Medical Emergency",
        "Acute medical event requiring responder assessment",
        "Trained medical responder / event first-aid lead (confirm locally)",
        1.2,
        _signals(
            ("collapse", r"\b(collaps\w*|unconscious|unresponsive|faint\w*)\b", 1.5),
            ("chest_pain", r"\b(chest pain|severe breathing difficulty|not breathing|seizure)\b", 1.5),
            ("event", r"\b(event|gathering|competition|ceremony)\b", 0.25),
            ("medical_request", r"\b(medical emergency|urgent medical help|ambulance)\b", 1.4),
        ),
    ),
    _DomainRule(
        "transportation_safety",
        "Transportation Safety",
        "Vehicle operation / passenger safety incident",
        "Transport Coordinator / Transport Safety Officer (confirm locally)",
        1.35,
        _signals(
            ("driver_distraction", r"\b(phone|mobile|texting|calling)\b.{0,50}\b(driv\w*|behind the wheel)\b", 1.5),
            ("vehicle_operation", r"\b(bus|shuttle|college vehicle|school vehicle|vehicle route)\b", 0.8),
            ("unsafe_driving", r"\b(speed\w*|reckless|unsafe driving|near miss|collision|brake failure)\b", 1.2),
            ("passengers", r"\b(passengers?|students aboard|onboard|on board)\b", 0.35),
        ),
    ),
    _DomainRule(
        "laboratory_chemical_incident",
        "Laboratory Safety",
        "Laboratory chemical spill / exposure concern",
        "Laboratory Safety Officer / Laboratory In-Charge (confirm locally)",
        1.35,
        _signals(
            ("chemical_spill", r"\b(chemical spill|spilled\s+(?:an?\s+)?(?:chemical|acid|reagent)|(?:unidentified|unknown)\s+(?:chemical|substance)\b.{0,30}\bspill\w*)\b", 1.6),
            ("laboratory_context", r"\b(lab(?:oratory)?|workshop|chemistry lab)\b", 0.7),
            ("exposure", r"\b(expos\w*|inhal\w*|skin contact|eye contact|burn\w*)\b", 0.7),
        ),
    ),
    _DomainRule(
        "electrical_infrastructure",
        "Electrical and Infrastructure Safety",
        "Electrical hazard / infrastructure safety complaint",
        "Facilities / Electrical Safety Officer (confirm locally)",
        1.35,
        _signals(
            ("active_electrical_hazard", r"\b(spark\w*|arcing|exposed wiring|live wire|electric shock|short circuit)\b", 1.7),
            ("electrical_context", r"\b(electrical|electricity|wiring|outlet|socket|power cable)\b", 0.7),
            ("facility_context", r"\b(hostel|dormitory|residence|corridor|building|classroom)\b", 0.3),
        ),
    ),
    _DomainRule(
        "fire_safety_incident",
        "Fire Safety",
        "Fire / smoke / evacuation incident",
        "Designated Fire / Building Safety Officer (confirm locally)",
        1.3,
        _signals(
            ("fire_smoke", r"\b(fire|smoke|fire alarm|burning smell|evacuat\w*)\b", 1.6),
            ("building_context", r"\b(building|hostel|laboratory|classroom|event venue)\b", 0.25),
        ),
    ),
    _DomainRule(
        "financial_fraud_response",
        "Financial Fraud",
        "Suspected payment scam / institutional impersonation",
        "Finance / Accounts and designated fraud-response authority (confirm locally)",
        1.45,
        _signals(
            ("explicit_fraud", r"\b(fraud\w*|scam\w*|fake payment|unauthori[sz]ed payment|fraudulent payment)\b", 1.5),
            ("fake_fee_request", r"\bfake\b.{0,60}\b(fee|tuition|payment|link|college)\b", 1.0),
            ("institutional_impersonation", r"\b(impersonat\w*|posing as|pretending to be)\b.{0,80}\b(college|university|institution|administration|finance|accounts|officer|official)\b", 1.25),
            ("payment_link", r"\b(personal|private|unofficial|payment)\s+(?:fee\s+)?link\b|\bpayment link\b", 0.8),
            ("payment_made", r"\b(payment|money|fee|amount)\b.{0,35}\b(received|paid|made|transferred|sent)\b|\b(paid|transferred|sent)\b.{0,35}\b(payment|fee|money)\b", 0.8),
            ("recipient_unreachable", r"\b(unreachable|uncontactable|stopped responding|no longer responds|cannot be reached)\b", 0.7),
            ("no_receipt", r"\b(no|missing|never received|did not receive)\b.{0,30}\b(receipt|official receipt)\b", 0.55),
            ("registration_threat", r"\b(threat\w*|warn\w*)\b.{0,80}\b(exam\w*|registration|enrol?ment)\b.{0,40}\b(cancel\w*|suspend\w*|block\w*)\b", 0.55),
        ),
    ),
    _DomainRule(
        "food_safety",
        "Food Safety",
        "Suspected food-related illness / cafeteria health concern",
        "Food Safety Officer / Canteen Manager and qualified medical responder (confirm locally)",
        1.25,
        _signals(
            ("food_related_symptoms", r"\b(stomach (?:discomfort|ache|pain|cramp\w*)|nausea|vomit\w*|diarrh\w*|food[-\s]?borne illness|food poisoning)\b", 0.95),
            ("food_service_context", r"\b(cafeteria|canteen|lunch|meal|food service)\b", 0.55),
            ("clustered_reports", r"\b(?:multiple|several|more than one)\s+(?:students?|people|diners?)\b.{0,80}\b(?:report\w*|experienc\w*|symptom\w*)\b", 0.35),
        ),
    ),
    _DomainRule(
        "digital_privacy",
        "Digital Privacy",
        "Unauthorized or non-consensual digital disclosure",
        "Privacy / Safeguarding reviewer or designated institutional authority (confirm locally)",
        1.35,
        _signals(
            ("private_content", r"\b(private|intimate|personal|confidential)\s+(?:photos?|photographs?|images?|messages?|records?|information)\b", 0.9),
            ("nonconsensual_sharing", r"\b(shared|posted|forwarded|published|uploaded|leaked|distributed)\b.{0,80}\b(without consent|without permission|non[-\s]?consensual|unauthori[sz]ed)\b|\b(without consent|without permission|non[-\s]?consensual)\b.{0,80}\b(shared|posted|forwarded|published|uploaded|leaked)\b", 1.15),
            ("online_channel", r"\b(social media|online|group chat|messaging app|platform)\b", 0.25),
        ),
    ),
    _DomainRule(
        "cybersecurity",
        "Cybersecurity",
        "Unauthorized account access / cybersecurity incident",
        "IT Security / designated account-security responder (confirm locally)",
        1.35,
        _signals(
            ("unauthorized_access", r"\b(unauthori[sz]ed access|account compromis\w*|hacked|accessed\b.{0,80}\bwithout (?:permission|authori[sz]ation))\b", 1.45),
            ("suspicious_system_access", r"\b(suspicious|unusual|unknown|unrecognized|unrecognised|unexpected)\b.{0,60}\b(access|login|sign[ -]?in|session)\b|\b(access|login|sign[ -]?in|session)\b.{0,60}\b(suspicious|unusual|unknown|unrecognized|unrecognised|unexpected)\b", 1.0),
            ("institutional_computer_system", r"\b(college|university|institutional)\s+(?:computer\s+)?(?:system|network|server|database)\b|\b(computer system|computer network|system access|network access)\b", 0.55),
            ("college_account", r"\b(college|university|institutional)\s+(?:email|mail|account|portal)\b|\b(email account|mailbox)\b", 0.65),
            ("suspicious_activity", r"\b(messages? (?:sent|deleted) (?:that|which) (?:i|the owner) did not|password reset|unknown login|suspicious login|account takeover)\b", 0.7),
            ("phishing", r"\b(phishing|malware|ransomware|credential theft)\b", 1.3),
        ),
    ),
    _DomainRule(
        "student_safeguarding",
        "Student Safeguarding",
        "Harassment / bullying / safeguarding complaint",
        "Designated Student Safeguarding / Harassment reviewer (confirm locally)",
        1.25,
        _signals(
            ("harassment", r"\b(harass\w*|bully\w*|ragging|intimidat\w*|stalk\w*|extort\w*|threaten\w*|humiliat\w*)\b", 1.2),
            ("repeated_or_unwanted", r"\b(repeated|ongoing|unwanted|afraid to attend|confidentially|retaliat\w*|forwarding)\b", 0.5),
            ("online_abuse", r"\b(insulting comments?|abusive messages?|insult\w* comments?)\b", 0.8),
        ),
    ),
    _DomainRule(
        "scholarship_financial_aid",
        "Scholarship and Financial Aid",
        "Scholarship / financial aid disbursement delay",
        "Scholarship / Financial Aid Office (confirm locally)",
        1.2,
        _signals(
            ("scholarship", r"\b(scholarship|financial aid|grant disbursement)\b", 1.05),
            ("payment_delay", r"\b(delay\w*|late|not arrived|not credited|pending|missing|overdue|deadline)\b", 0.6),
            ("student_account", r"\b(student|beneficiar\w*)\b.{0,50}\b(account|tuition|fee|payment)\b", 0.25),
        ),
    ),
    _DomainRule(
        "academic_distress",
        "Academic Stress & Student Wellbeing",
        "Academic Pressure & Emotional Support",
        "Faculty Mentor / Student Support Coordinator (confirm locally)",
        1.25,
        _signals(
            ("academic_pressure", r"\b(exam\w*|examination\w*|coursework|studies|academic pressure|academic stress|semester exams?|examination pressure|worried about (?:the )?exams?)\b", 0.5),
            ("academic_setback", r"\b(failed\s+(?:(?:two|three|multiple)\s+)?(?:internal\s+)?(?:exams?|examinations?|subjects?)|missing classes|not submitting assignments?|academic setback|poor academic performance)\b", 0.9),
            ("distress_disclosure", r"\b(emotionally distressed|disappointed in (?:myself|themselves)|afraid of disappointing (?:their |the )?family|fear of disappointing (?:their |the )?family|difficulty concentrating|difficulties concentrating|unable to concentrate|difficulty focusing|trouble sleeping|sleep difficulties)\b", 0.85),
            ("emotional_distress", r"\b(overwhelmed|distress\w*|anxious|anxiety|academic anxiety|worried|worry|panic|hopeless\w*|burnout|sleep difficult\w*|trouble sleeping|insomnia|unable to sleep)\b", 0.7),
            ("academic_wellbeing_request", r"\b(counsell?or|counsell?ing|student wellbeing|wellbeing service)\b", 0.9),
            ("support_request", r"\b(counsell?or|counsell?ing|student wellbeing|academic support|academic guidance|support|help|mentor|teacher)\b", 0.35),
        ),
    ),
    _DomainRule(
        "academic_administration",
        "Academic Administration",
        "Academic administration / registration / attendance matter",
        "Registrar / Academic Administration Office (confirm locally)",
        1.1,
        _signals(
            ("academic_process", r"\b(exam registration|course registration|enrol?ment|timetable|attendance|transcript|coursework|examination)\b", 0.65),
            ("administrative_request", r"\b(deadline|correction|reschedul\w*|appeal|administrative|registration status)\b", 0.6),
        ),
    ),
    _DomainRule(
        "hostel_facility_management",
        "Hostel and Facility Management",
        "Hostel / residential facility maintenance concern",
        "Hostel Warden and Facilities / Maintenance responder (confirm locally)",
        1.15,
        _signals(
            ("residential_setting", r"\b(hostel|dormitory|residence|residential block)\b", 0.65),
            ("facility_issue", r"\b(maintenance|water leak|plumbing|broken|repair|outage|facility complaint)\b", 0.75),
        ),
    ),
    _DomainRule(
        "mental_wellness",
        "Mental Wellness",
        "Emotional wellbeing / supportive check-in concern",
        "Qualified wellbeing professional or designated support contact (confirm locally)",
        1.2,
        _signals(
            ("wellbeing_concern", r"\b(depress\w*|anxious|anxiety|panic|hopeless\w*|lonely|distress\w*|overwhelmed|insomnia|trouble sleeping|sleep difficult\w*)\b", 1.25),
            ("self_harm", r"\b(suicid\w*|self[-\s]?harm|planning to harm|end (?:my|their) life|overdos\w*|kill (?:myself|themselves)|(?:may|might|plan(?:ning)? to|thinking about|intend(?:ing)? to)\s+(?:hurt|harm)\s+(?:myself|themself|themselves))\b", 1.5),
        ),
    ),
    _DomainRule(
        "general_support",
        "General Institutional Support",
        "Unclassified institutional concern",
        "Qualified institutional reviewer (confirm locally)",
        0.0,
        (),
    ),
)

FIRST_RESPONDER_BY_PROFILE = {rule.profile: rule.responder for rule in DOMAIN_RULES}

SETTING_SIGNALS = (
    ("College transport / vehicle", re.compile(r"\b(bus|shuttle|vehicle|transport route|driving)\b", re.I)),
    ("Laboratory / workshop", re.compile(r"\b(lab(?:oratory)?|workshop|chemistry lab)\b", re.I)),
    ("Hostel / residential facility", re.compile(r"\b(hostel|dormitory|residence|residential block)\b", re.I)),
    ("College event / venue", re.compile(r"\b(event|gathering|competition|ceremony|venue)\b", re.I)),
    ("Digital / online environment", re.compile(r"\b(email|social media|online|group chat|platform|account compromise)\b", re.I)),
    ("Financial / administrative services", re.compile(r"\b(fee|tuition|payment|finance|accounts office|scholarship)\b", re.I)),
    ("College / Academic Institution", re.compile(r"\b(classroom|lecture|exam(?:ination)? hall|semester exams?|internal examinations?|academic stress|academic pressure|examination pressure|department|class teacher|college|university|engineering student|academic institution)\b", re.I)),
    ("Campus / institutional setting", re.compile(r"\b(on campus|campus building|college premises|university premises)\b", re.I)),
)

PEOPLE_SIGNALS = (
    ("Student", re.compile(r"\b(student|students|undergraduate|learner|scholar)\b", re.I)),
    ("Person described", re.compile(r"\b(person|individual|caller|employee|worker|staff member)\b", re.I)),
    ("Classmates / peers", re.compile(r"\b(classmates|peers|roommates|friends)\b", re.I)),
    ("Bus passengers", re.compile(r"\b(passengers?|students aboard|onboard|on board)\b", re.I)),
    ("Driver", re.compile(r"\b(bus driver|driver|operator)\b", re.I)),
    ("Event attendees", re.compile(r"\b(attendees?|participants?|audience|visitors)\b", re.I)),
    ("Staff / faculty", re.compile(r"\b(staff|teacher|professor|lecturer|instructor)\b|\bfaculty\s+(?:member|members)\b", re.I)),
)

ROLE_SIGNALS = (
    ("Faculty / teacher", re.compile(r"\b(teacher|faculty|professor|lecturer|instructor|academic advisor|mentor)\b", re.I)),
    ("Finance / Accounts staff", re.compile(r"\b(finance|accounts officer|bursar|financial aid officer)\b", re.I)),
    ("Transport staff", re.compile(r"\b(bus driver|transport coordinator|transport officer)\b", re.I)),
    ("Laboratory staff", re.compile(r"\b(lab(?:oratory)? in[-\s]?charge|lab assistant|safety officer)\b", re.I)),
    ("Hostel staff", re.compile(r"\b(warden|hostel staff|caretaker)\b", re.I)),
    ("IT staff", re.compile(r"\b(IT support|IT administrator|system administrator|security administrator)\b", re.I)),
    ("Institutional administration", re.compile(r"\b(registrar|administration officer|student affairs officer)\b", re.I)),
    ("Suspected external caller", re.compile(r"\b(caller|sender|unknown person)\b", re.I)),
)

URGENT_SAFETY_SIGNALS = (
    ("self-harm / suicidal indicator", re.compile(r"\b(suicid\w*|self[-\s]?harm|planning to harm|end (?:my|their) life|overdos\w*|(?:may|might|plan(?:ning)? to|thinking about|intend(?:ing)? to)\s+(?:hurt|harm)\s+(?:myself|themself|themselves))\b", re.I)),
    ("acute medical indicator", re.compile(r"\b(collaps\w*|unconscious|unresponsive|chest pain|not breathing|severe breathing difficulty|seizure)\b", re.I)),
    ("active transport hazard", re.compile(r"\b(bus|vehicle|shuttle)\b.{0,80}\b(phone|mobile|texting|calling)\b.{0,40}\b(driv\w*|wheel)\b|\b(phone|mobile|texting|calling)\b.{0,50}\b(driv\w*|wheel)\b", re.I)),
    ("active chemical / fire / electrical hazard", re.compile(r"\b(chemical spill|(?:unidentified|unknown)\s+(?:chemical|substance)\b.{0,30}\bspill\w*|fire|smoke|spark\w*|arcing|exposed wiring|live wire|electric shock)\b", re.I)),
    ("immediate violence / injury indicator", re.compile(r"\b(weapon|assault|violent attack|serious injury|uncontrolled bleeding)\b", re.I)),
)

PROMPT_REVIEW_SIGNALS = (
    ("active account compromise", re.compile(r"\b(unauthorized access|account compromis\w*|hacked|unknown login|phishing|accessed\b.{0,80}\bwithout (?:permission|authori[sz]ation)|suspicious\b.{0,60}\baccess\b|unusual\b.{0,60}\baccess\b)\b", re.I)),
    ("clustered food-related symptoms", re.compile(r"\b(?:multiple|several|more than one)\s+(?:students?|people|diners?)\b.{0,100}\b(?:stomach|nausea|vomit\w*|diarrh\w*|ill|sick|symptom\w*)\b|\b(?:stomach discomfort|nausea|vomit\w*|diarrh\w*)\b.{0,100}\b(?:cafeteria|canteen|lunch|meal|food)\b", re.I)),
    ("financial loss / suspected payment scam", re.compile(r"\b(fraud\w*|scam\w*|impersonat\w*|payment link|payment made|unreachable caller|no receipt)\b", re.I)),
    ("safeguarding / harassment concern", re.compile(r"\b(harass\w*|bully\w*|ragging|intimidat\w*|stalk\w*|retaliat\w*)\b", re.I)),
)


def _find_evidence(description: str, signals: tuple[_Signal, ...]) -> tuple[list[EvidenceSpan], float]:
    evidence: list[EvidenceSpan] = []
    seen: set[str] = set()
    score = 0.0
    for signal in signals:
        match = signal.pattern.search(description)
        if match and signal.kind not in seen:
            seen.add(signal.kind)
            evidence.append(
                EvidenceSpan(
                    kind=signal.kind,
                    text=match.group(0),
                    start=match.start(),
                    end=match.end(),
                )
            )
            score += signal.weight
    return evidence, score


def _first_match(description: str, signals: tuple[tuple[str, re.Pattern[str]], ...]) -> str | None:
    return next((label for label, pattern in signals if pattern.search(description)), None)


def assess_scenario(description: str, scenario_id: str) -> ScenarioAssessment:
    """Create one validated domain, context, responder, and urgency assessment."""
    candidates: list[tuple[_DomainRule, list[EvidenceSpan], float]] = []
    for rule in DOMAIN_RULES:
        evidence, score = _find_evidence(description, rule.signals)
        if rule.profile != "general_support" and score >= rule.minimum_score:
            candidates.append((rule, evidence, score))

    candidates.sort(key=lambda item: (item[2], len(item[1])), reverse=True)
    if candidates:
        primary_rule, primary_evidence, primary_score = candidates[0]
        secondary = [
            item[0].domain
            for item in candidates[1:]
            if item[0].domain != primary_rule.domain and item[2] >= max(0.7, primary_score * 0.35)
        ]
        uncertain = False
        confidence = min(0.96, 0.55 + primary_score * 0.12)
        incident_type = primary_rule.incident_type
        if primary_rule.profile == "transportation_safety" and any(
            item.kind == "driver_distraction" for item in primary_evidence
        ):
            incident_type = "Distracted Driving / Passenger Safety Concern"
        elif primary_rule.profile == "cybersecurity" and any(
            item.kind == "suspicious_system_access" for item in primary_evidence
        ):
            incident_type = "Suspicious institutional system access / cybersecurity incident"
        domain = primary_rule.domain
        profile = primary_rule.profile
    else:
        payment_link = re.search(r"\b(payment link|personal fee link|payment request)\b", description, re.I)
        if payment_link:
            primary_rule = next(rule for rule in DOMAIN_RULES if rule.profile == "financial_fraud_response")
            primary_evidence = [
                EvidenceSpan(
                    kind="unverified_payment_request",
                    text=payment_link.group(0),
                    start=payment_link.start(),
                    end=payment_link.end(),
                )
            ]
            secondary = ["Financial Fraud Risk (Unverified)"]
            uncertain = True
            confidence = 0.42
            incident_type = "Unverified payment request — confirm with Finance / Accounts"
            domain = "Financial / Administrative Services"
            profile = "financial_fraud_response"
        else:
            primary_rule = next(rule for rule in DOMAIN_RULES if rule.profile == "general_support")
            primary_evidence = []
            secondary = []
            uncertain = True
            confidence = 0.2
            incident_type = "Unclassified institutional concern"
            domain = primary_rule.domain
            profile = primary_rule.profile

    all_support = list(primary_evidence)
    for rule, evidence, score in candidates[1:]:
        if rule.domain in secondary:
            all_support.extend(evidence)

    safety_indicators = [
        EvidenceSpan(kind=label, text=match.group(0), start=match.start(), end=match.end())
        for label, pattern in URGENT_SAFETY_SIGNALS
        if (match := pattern.search(description))
    ]
    prompt_indicators = [
        EvidenceSpan(kind=label, text=match.group(0), start=match.start(), end=match.end())
        for label, pattern in PROMPT_REVIEW_SIGNALS
        if (match := pattern.search(description))
    ]
    if safety_indicators:
        urgency: Literal["immediate", "prompt", "routine", "uncertain"] = "immediate"
    elif prompt_indicators:
        urgency = "prompt"
    elif uncertain:
        urgency = "uncertain"
    else:
        urgency = "routine"

    setting = _first_match(description, SETTING_SIGNALS)
    people = [label for label, pattern in PEOPLE_SIGNALS if pattern.search(description)]
    roles = [label for label, pattern in ROLE_SIGNALS if pattern.search(description)]
    if re.search(r"\bfaculty mentor\b", description, re.I):
        roles = ["Faculty Mentor" if role == "Faculty / teacher" else role for role in roles]
        if "Faculty Mentor" not in roles:
            roles.insert(0, "Faculty Mentor")
    responder = FIRST_RESPONDER_BY_PROFILE[profile]
    if profile == "academic_distress":
        if re.search(r"\bfaculty mentor\b", description, re.I):
            responder = "Faculty Mentor / Student Support Coordinator (confirm locally)"
        elif re.search(r"\bclass teacher\b", description, re.I):
            responder = "Class Teacher / Student Support Coordinator (confirm locally)"
        elif re.search(r"\bacademic advisor\b", description, re.I):
            responder = "Academic Advisor / Student Support Coordinator (confirm locally)"
    missing_information: list[str] = []
    uncertainty_reasons: list[str] = []
    if not setting:
        missing_information.append("Specific setting was not stated in the scenario.")
    if not people:
        missing_information.append("Affected people were not explicitly identified.")
    if not roles:
        missing_information.append("No institutional roles were explicitly named.")
    if uncertain:
        uncertainty_reasons.append("Available scenario evidence does not establish a confident incident domain.")
        missing_information.append("Qualified human review must confirm the incident type and applicable institutional procedure.")

    immediate = urgency == "immediate"
    requires_escalation = immediate or profile in {
        "financial_fraud_response",
        "food_safety",
        "digital_privacy",
        "cybersecurity",
        "student_safeguarding",
    }
    summary = " ".join(
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", description.strip())
        if sentence.strip()
    )[:320]
    return ScenarioAssessment(
        scenario_id=scenario_id,
        primary_domain=domain,
        domain_profile=profile,
        secondary_concerns=secondary,
        incident_type=incident_type,
        primary_setting=setting,
        affected_people=people,
        relevant_roles=roles,
        supporting_evidence=all_support,
        classification_confidence=round(confidence, 2),
        classification_uncertain=uncertain,
        urgency=urgency,
        safety_indicators=safety_indicators + prompt_indicators,
        recommended_first_responder=responder,
        human_review_required=True,
        escalation_required=requires_escalation,
        immediate_human_intervention=immediate,
        uncertainty_reasons=uncertainty_reasons,
        missing_information=missing_information,
        scenario_summary=summary,
        scenario_fingerprint=hashlib.sha256(description.strip().encode("utf-8")).hexdigest(),
    )
