"""Agent 4: Response Agent — drafts dynamic scenario-specific operational procedure."""

from __future__ import annotations

from typing import Any

from services.llm_service import SAFETY_DISCLAIMER_TEXT, generate_operational_summary


_DEPARTMENT_BY_PROFILE = {
    "transportation_safety": "Transport operations or safety function designated locally",
    "laboratory_chemical_incident": "Laboratory safety function designated locally",
    "electrical_infrastructure": "Facilities or electrical-safety function designated locally",
    "fire_safety_incident": "Building or fire-safety function designated locally",
    "medical_emergency": "Medical services or event-health function designated locally",
    "food_safety": "Food-safety or cafeteria function designated locally",
    "financial_fraud_response": "Finance/accounts function designated locally",
    "digital_privacy": "Privacy or safeguarding function designated locally",
    "cybersecurity": "Information-technology security function designated locally",
    "student_safeguarding": "Student safeguarding function designated locally",
    "scholarship_financial_aid": "Scholarship or financial-aid function designated locally",
    "academic_distress": "Academic advising or student-support function designated locally",
    "mental_wellness": "Student wellbeing function designated locally",
    "academic_administration": "Academic administration or records function designated locally",
    "hostel_facility_management": "Residential-life or facilities function designated locally",
    "general_support": "Relevant institutional function designated locally",
}

_STEP_TITLES = (
    "Incident Reporting",
    "Initial Assessment",
    "Immediate Actions",
    "Responsible Person",
    "SOP-Based Procedure",
    "Escalation",
    "Follow-Up",
    "Documentation and Closure",
)

_PROFILE_PROCEDURES: dict[str, dict[str, tuple[str, ...]]] = {
    "academic_distress": {
        "actions": (
            "Speak with the student privately and respectfully",
            "Listen to the student's academic and emotional concerns",
            "Clarify academic needs and check for any newly disclosed safety concern",
            "Agree whether a department academic lead or HOD should be involved",
            "Arrange locally available academic guidance with the student's agreement",
            "Offer an optional referral to qualified counselling or wellbeing support",
            "Assign a human support owner and agree a follow-up",
            "Document the support and leave closure to an authorized human reviewer",
        ),
        "instructions": (
            "The faculty mentor should offer a private conversation, acknowledge the concern, and avoid promises or assumptions.",
            "Let the student describe examination results, pressure, concentration difficulties, and family concerns without judgment or diagnosis.",
            "Ask what support the student wants. Clarify any immediate safety concern without presuming an emergency or assuming the student is safe.",
            "Discuss involving the department academic lead or HOD only when appropriate, locally authorized, and consistent with confidentiality requirements.",
            "With the student's agreement, identify locally confirmed options such as subject-faculty guidance, study planning, academic advising, or remedial support. Do not promise availability or outcomes.",
            "If appropriate, offer—not require—a referral to a qualified counsellor or wellbeing service. Do not provide clinical advice.",
            "Confirm who will coordinate the agreed academic support or accepted referral and when the student should next check in.",
            "Record only the minimum factual information through the locally confirmed confidential process. A qualified human decides when closure is appropriate.",
        ),
        "owners": (
            "Faculty Mentor / Student Support Coordinator (confirm locally)",
            "Faculty Mentor / Student Support Coordinator (confirm locally)",
            "Faculty Mentor / Student Support Coordinator (confirm locally)",
            "Faculty Mentor; department academic lead / HOD only if appropriate and locally authorized",
            "Faculty Mentor / Academic Advisor (confirm local availability)",
            "Qualified counsellor / Student Wellbeing Service (if accepted; confirm locally)",
            "Assigned faculty mentor or support coordinator",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "If immediate danger or another urgent safety concern is disclosed, involve a qualified human responder immediately using verified local procedures; do not diagnose or assume safety."
        ,),
    },
    "transportation_safety": {
        "actions": (
            "Address any ongoing passenger exposure through the verified transport-safety route",
            "Establish whether unsafe driving is ongoing and whether anyone reports injury",
            "Notify the designated transport-safety responder with observed facts",
            "Avoid directing passengers to confront or control the driver",
            "Preserve the report details through the approved reporting channel",
            "Escalate an active hazard, collision, or injury through verified urgent procedures",
            "Track the transport response and any remaining passenger-safety concern",
            "Document facts and leave findings and closure to an authorized human",
        ),
        "instructions": (
            "If the vehicle is in motion or an immediate hazard exists, use the locally verified urgent reporting route. Do not ask a passenger to take control of the vehicle.",
            "Clarify the vehicle, route, time, observed behavior, and whether the hazard continues. Do not infer facts or place anyone at additional risk.",
            "Refer promptly to the locally designated transport coordinator or safety officer; share only the facts needed for response.",
            "Do not confront, distract, or attempt to physically intervene with the driver. Any operational control belongs to authorized transport personnel.",
            "Keep a factual account and any voluntarily supplied evidence in the approved channel; do not circulate it broadly.",
            "For an active threat to passengers, collision, or reported injury, follow verified local emergency procedures and involve qualified responders.",
            "A human transport owner should confirm receipt, review the concern, and decide any further action under local procedure.",
            "Record the report, notifications, and follow-up. Do not state that the driver or passengers were safe without verified review.",
        ),
        "owners": (
            "Transport Coordinator / Transport Safety Officer (confirm locally)",
            "Transport Coordinator / Transport Safety Officer (confirm locally)",
            "Transport Coordinator / Transport Safety Officer (confirm locally)",
            "Designated transport-safety responder",
            "Assigned transport-safety reviewer",
            "Qualified local emergency responder / transport-safety authority",
            "Assigned transport-safety reviewer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "If unsafe driving is ongoing, a collision or injury is reported, or passenger exposure increases, escalate through verified local urgent procedures."
        ,),
    },
    "laboratory_chemical_incident": {
        "actions": (
            "Stop the practical session and use the laboratory emergency procedure to move students and staff away from the spill.",
            "Do not touch, smell, identify, or attempt to clean the unknown chemical.",
            "Immediately notify the Laboratory Safety Officer, laboratory in-charge, or designated emergency authority.",
            "From a safe position, determine whether anyone may have been exposed and arrange qualified medical assessment if exposure or symptoms are suspected.",
            "Because the container label is damaged, treat the chemical as unidentified and do not guess its identity.",
            "Authorized personnel consult the relevant SDS, chemical inventory, and approved institutional chemical-spill SOP without approaching or handling the substance.",
            "Restrict access until qualified personnel assess the area and authorize clearance.",
            "Record the incident, actions taken, responsible persons, and required follow-up.",
        ),
        "instructions": (
            "Stop the practical activity. Use the laboratory's approved emergency procedure to move students and staff away from the spill. Keep people away and alert nearby occupants only if it is safe to do so; do not cross or enter the affected area.",
            "Do not touch the unknown chemical. Do not smell the unknown chemical. Do not identify the unknown chemical. Do not clean the unknown chemical. Do not neutralize or dispose of it.",
            "Immediately notify the Laboratory Safety Officer, laboratory in-charge, or designated emergency authority through the locally verified route. Do not invent or assume an emergency contact.",
            "From a safe position, determine whether anyone may have been exposed and arrange qualified medical assessment if exposure or symptoms are suspected. Do not approach the spill to check. Use verified local procedures for any medical response.",
            "The container label is damaged, so treat the liquid as unidentified. Do not guess its identity because the container label is damaged. Do not infer identity from appearance.",
            "Authorized personnel consult the relevant Safety Data Sheet (SDS), chemical inventory, and approved institutional chemical-spill SOP without approaching or handling the substance. Do not approach the spill or handle the container to obtain this information. Follow only qualified direction; this system gives no cleanup instructions.",
            "Keep access restricted until qualified personnel assess the area and authorize clearance. Keep people away. Do not reopen or re-enter the area based on an automated response.",
            "Record the incident, reported facts, actions taken, persons responsible or notified, handoff status, and required follow-up through the locally approved process.",
        ),
        "owners": (
            "Laboratory assistant present; Laboratory Safety Officer / Laboratory In-Charge (confirm locally)",
            "People present; Laboratory Safety Officer / Laboratory In-Charge (confirm locally)",
            "Laboratory Safety Officer / Laboratory In-Charge (confirm locally)",
            "Qualified laboratory or medical responder",
            "Laboratory Safety Officer / Laboratory In-Charge (confirm locally)",
            "Authorized laboratory safety personnel",
            "Qualified laboratory safety responder",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "An unknown liquid with a damaged label, possible exposure or symptoms, fumes, or immediate danger requires prompt qualified laboratory and, where needed, medical response through verified local procedures."
        ,),
    },
    "electrical_infrastructure": {
        "actions": (
            "Keep people away from the reported electrical or structural hazard",
            "Clarify its reported location and whether anyone is injured or exposed",
            "Notify the locally designated facilities or safety responder",
            "Do not touch, test, repair, or move the hazardous item",
            "Follow only an approved procedure carried out by qualified personnel",
            "Escalate active danger or injury through verified urgent procedures",
            "Have authorized personnel confirm any restriction or repair follow-up",
            "Document the report and leave safety confirmation to qualified personnel",
        ),
        "instructions": (
            "Keep clear and warn others only if it can be done without approaching the hazard. Do not touch exposed wiring or damaged structures.",
            "Record the location and observed facts from a safe position; do not inspect or test the hazard.",
            "Contact the designated facilities, electrical-safety, or campus-safety responder through the verified reporting route.",
            "Do not operate switches, handle cables, attempt repairs, or move damaged infrastructure. Only qualified personnel may take technical action.",
            "Refer the matter to an authorized specialist and follow the approved site procedure; this system provides no repair instructions.",
            "If there is active danger, shock, fire, collapse risk, or injury, use verified emergency procedures and qualified responders.",
            "The authorized facilities or safety owner determines access restrictions, repair, and any re-entry or reopening.",
            "Record observations, notifications, and follow-up. Do not declare the hazard resolved without qualified confirmation.",
        ),
        "owners": (
            "Facilities / Electrical Safety Officer (confirm locally)",
            "Facilities / Electrical Safety Officer (confirm locally)",
            "Facilities / Electrical Safety Officer (confirm locally)",
            "Qualified facilities or safety responder",
            "Qualified specialist",
            "Qualified local emergency responder",
            "Authorized facilities owner",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Active electrical danger, structural instability, shock, fire, or injury requires immediate qualified response through verified local procedures."
        ,),
    },
    "fire_safety_incident": {
        "actions": (
            "Follow the site's fire alarm and evacuation procedure",
            "Move away from smoke or fire using the posted safe route",
            "Notify the designated building or fire-safety responder",
            "Do not re-enter or attempt firefighting unless trained and directed under approved procedure",
            "Account for reported people only from a safe location",
            "Escalate through verified emergency procedures if fire or smoke is active",
            "Wait for authorized personnel to confirm any next steps",
            "Document the incident after reaching safety; do not self-authorize re-entry",
        ),
        "instructions": (
            "Activate the locally approved alarm/response process if needed and safe; prioritize the posted fire procedure.",
            "Use the building's posted evacuation route. Do not use elevators or enter smoke-affected areas.",
            "Notify the designated building or fire-safety officer through the approved urgent channel.",
            "Do not re-enter, investigate, or attempt technical firefighting unless trained and specifically directed under the approved procedure.",
            "Share information about people believed to be affected with responders without entering the hazard area.",
            "Use verified emergency procedures and qualified responders when fire, smoke, or immediate danger is present.",
            "Only authorized safety personnel can advise on re-entry, occupancy, or reopening.",
            "Record the report and handoff once safe. Do not declare the building or area safe.",
        ),
        "owners": (
            "Designated Fire / Building Safety Officer (confirm locally)",
            "Designated Fire / Building Safety Officer (confirm locally)",
            "Designated Fire / Building Safety Officer (confirm locally)",
            "Qualified fire-safety responder",
            "Qualified fire-safety responder",
            "Qualified local emergency responder",
            "Authorized building-safety personnel",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Active fire, smoke, a fire alarm, or anyone possibly trapped or injured requires immediate action under verified local emergency procedures."
        ,),
    },
    "medical_emergency": {
        "actions": (
            "Summon a qualified medical responder immediately using the verified local route",
            "Share the person's reported condition and location without diagnosing",
            "Follow only the qualified responder's or approved emergency instructions",
            "Do not move or treat the person unless trained and directed or immediate danger requires it",
            "Keep access available for qualified responders without creating additional risk",
            "Escalate through verified emergency procedures if urgent help is not yet responding",
            "Transfer relevant factual observations to the qualified responder",
            "Record the handoff and leave clinical decisions to qualified personnel",
        ),
        "instructions": (
            "Use the institution's verified emergency process to contact a trained medical responder. Do not delay for automated assessment.",
            "Provide the observed facts and location; do not diagnose, estimate severity, or declare the person safe.",
            "Provide assistance only within your training and the approved procedure. Do not offer unsupported medical instructions.",
            "Avoid moving or treating the person unless the responder or approved procedure directs it, or remaining in place presents immediate danger.",
            "Follow qualified direction and avoid crowding or obstructing response.",
            "If the condition appears urgent or help is delayed, follow the verified local emergency escalation route.",
            "Share only factual observations needed for responder assessment; protect privacy.",
            "Document the time, actions, and receiving responder if known. Clinical assessment and case closure belong to qualified humans.",
        ),
        "owners": (
            "Trained Medical Responder / Event First-Aid Lead (confirm locally)",
            "Trained Medical Responder / Event First-Aid Lead (confirm locally)",
            "Qualified medical responder",
            "Qualified medical responder",
            "Event or site responder",
            "Qualified local emergency responder",
            "Qualified medical responder",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "A collapse, unresponsiveness, breathing difficulty, seizure, or other reported urgent condition requires immediate qualified medical response."
        ,),
    },
    "food_safety": {
        "actions": (
            "Record the reported shared meal, timing, and number of people reporting symptoms without claiming a cause",
            "Notify the designated food-safety or cafeteria authority with the reported facts",
            "Stop serving or consuming the specifically suspected food through the approved local process",
            "Do not taste, test, or handle suspected food, containers, or samples",
            "Refer people reporting symptoms for qualified medical assessment through the verified local route",
            "Use verified urgent procedures if anyone reports severe symptoms or immediate danger",
            "Have qualified personnel decide any restriction, investigation, or return to service",
            "Document reports, notifications, responsible persons, and follow-up for human review",
        ),
        "instructions": (
            "Record the meal or food item if known, approximate time, number of reports, and stated symptoms. Do not infer or claim a cause.",
            "Promptly notify the locally designated food-safety officer or cafeteria manager using the verified reporting route.",
            "If a specific food is reasonably suspected, stop its service or consumption through the locally approved process; authorized personnel decide any broader restriction.",
            "Do not taste, test, collect, or handle suspected food, containers, or samples. Preserve records only as directed by authorized personnel.",
            "People reporting symptoms should be referred for qualified medical assessment through the verified local route. Do not diagnose or provide treatment instructions.",
            "If anyone reports severe symptoms, collapse, breathing difficulty, or immediate danger, use verified urgent procedures and qualified responders.",
            "Qualified food-safety or institutional personnel determine any inspection, restriction, investigation, and return-to-service decision.",
            "Document reported facts, notifications, responsible persons, handoff, and follow-up without stating an unconfirmed cause.",
        ),
        "owners": (
            "Food Safety Officer / Canteen Manager (confirm locally)",
            "Food Safety Officer / Canteen Manager (confirm locally)",
            "Authorized cafeteria or food-safety personnel",
            "Qualified food-safety personnel",
            "Qualified medical responder",
            "Qualified local emergency responder",
            "Authorized food-safety personnel",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Multiple symptom reports after a shared meal require prompt review by the designated food-safety or cafeteria authority; severe symptoms or immediate danger require qualified medical response through verified local procedures."
        ,),
    },
    "financial_fraud_response": {
        "actions": (
            "Stop further payment or interaction through the suspicious request",
            "Establish what was received, clicked, or paid without exposing credentials",
            "Preserve available transaction and message details securely",
            "Verify payment instructions through an independently verified official channel",
            "Refer the concern promptly to the designated finance or fraud-response function",
            "Escalate reported financial loss or account compromise through verified procedures",
            "Track the human review and any institution-approved next step",
            "Document facts and do not promise recovery or close before review",
        ),
        "instructions": (
            "Do not send more money, use the suspicious link, or reply with sensitive information. Do not confront the sender.",
            "Ask what request was received and whether any payment or credential disclosure occurred; do not request passwords, one-time codes, or full payment credentials.",
            "Retain only available messages, transaction references, and timestamps through a locally approved secure process. Do not alter or circulate evidence.",
            "Use a separately verified official channel, not the contact details in the suspicious message, to check the request.",
            "Notify the finance/accounts office or designated fraud-response authority through the locally confirmed process.",
            "If money was transferred or an account may be compromised, promptly use verified institutional and financial-provider reporting routes.",
            "A qualified human determines investigation, account action, and any communication with the student.",
            "Record the report, evidence location, notifications, and follow-up. Do not guarantee reimbursement or claim a case resolved.",
        ),
        "owners": (
            "Staff member receiving the report",
            "Finance / Accounts and designated fraud-response authority (confirm locally)",
            "Assigned finance/fraud reviewer",
            "Finance / Accounts and designated fraud-response authority (confirm locally)",
            "Finance / Accounts and designated fraud-response authority (confirm locally)",
            "Designated fraud-response authority",
            "Assigned human reviewer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "A completed payment, credential disclosure, or continuing fraudulent request requires prompt review through verified finance and account-support procedures."
        ,),
    },
    "digital_privacy": {
        "actions": (
            "Avoid forwarding or reposting the private material",
            "Check immediate support needs and preserve only necessary facts",
            "Report the disclosure to the designated privacy or safeguarding reviewer",
            "Use the locally approved confidential evidence-handling route",
            "Offer support without contacting or confronting the alleged distributor",
            "Refer any continuing risk or safeguarding concern to a qualified human",
            "Track the review and any approved platform or institutional action",
            "Document minimally and protect the person's confidentiality",
        ),
        "instructions": (
            "Do not forward, repost, download, or make extra copies of private content. Do not ask others to circulate it as proof.",
            "Ask what support is needed and whether there is an immediate safety concern. Avoid diagnosing or assigning blame.",
            "Notify the locally designated privacy or safeguarding function; share only the minimum necessary information.",
            "Preserve evidence only as directed by the approved institutional process. Do not independently investigate or redistribute content.",
            "Offer the person a safe reporting/support route. Do not contact, threaten, or confront the alleged distributor.",
            "Promptly involve a qualified safeguarding/privacy reviewer if distribution is continuing, threats are present, or immediate danger is disclosed.",
            "A qualified human decides whether and how to request platform or institutional action; do not promise removal.",
            "Record the factual report, restricted evidence location, referral, and follow-up in the approved confidential record.",
        ),
        "owners": (
            "Privacy / Safeguarding reviewer or designated institutional authority (confirm locally)",
            "Privacy / Safeguarding reviewer or designated institutional authority (confirm locally)",
            "Privacy / Safeguarding reviewer or designated institutional authority (confirm locally)",
            "Authorized privacy reviewer",
            "Assigned safeguarding reviewer",
            "Qualified safeguarding responder",
            "Authorized privacy reviewer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Continuing distribution, threats, coercion, or an immediate safety concern requires prompt qualified privacy/safeguarding review through verified local procedures."
        ,),
    },
    "cybersecurity": {
        "actions": (
            "Report suspected account compromise to the designated IT security route",
            "Do not share passwords, one-time codes, or suspicious links",
            "Preserve available alerts and timestamps without altering evidence",
            "Have authorized IT personnel assess and direct containment",
            "Notify affected institutional service owners through the approved route",
            "Escalate active account misuse or data exposure promptly",
            "Confirm follow-up with the assigned IT security responder",
            "Document actions and leave account clearance to authorized IT staff",
        ),
        "instructions": (
            "Use the institution's verified IT/security reporting channel. Do not use contact details embedded in a suspicious message.",
            "Do not send credentials or one-time codes, open suspicious attachments, or attempt unapproved technical remediation.",
            "Keep available security alerts, message headers, and timing information using the approved process; do not delete or modify evidence.",
            "Only authorized IT security staff should decide containment, recovery, or account changes under approved procedures.",
            "The designated service owner should be notified through the local incident process if an institutional system is affected.",
            "If unauthorized access or data exposure is ongoing, promptly involve the designated IT security and privacy responders.",
            "A human IT responder confirms receipt and any authorized next steps; do not claim the account is secure prematurely.",
            "Record reported facts, notifications, and follow-up. Do not include passwords or sensitive credentials in case notes.",
        ),
        "owners": (
            "IT Security / designated account-security responder (confirm locally)",
            "IT Security / designated account-security responder (confirm locally)",
            "Assigned IT security responder",
            "Authorized IT security personnel",
            "IT Security / designated account-security responder (confirm locally)",
            "IT security / privacy responder (as applicable, confirm locally)",
            "Assigned IT security responder",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Ongoing unauthorized access, account takeover, or possible exposure of institutional or personal data requires prompt response through verified IT/security procedures."
        ,),
    },
    "student_safeguarding": {
        "actions": (
            "Receive the report privately and check immediate support needs",
            "Listen to the affected person's account without judgment",
            "Clarify immediate safety, ongoing contact, and preferred support",
            "Refer promptly to the designated safeguarding or harassment reviewer",
            "Avoid confrontation, investigation, or promises about outcomes",
            "Agree protective and support next steps with qualified human guidance",
            "Arrange confidential follow-up through the assigned reviewer",
            "Record factual information minimally and leave closure to an authorized human",
        ),
        "instructions": (
            "Offer a private conversation and ask whether the person needs immediate help. Do not promise absolute confidentiality.",
            "Allow the person to explain in their own words; do not interrogate, blame, or ask them to prove the report.",
            "Clarify whether the behavior is continuing or there is an immediate threat. Do not assume safety from missing details.",
            "Use the locally designated safeguarding/harassment channel and share only necessary facts with authorized reviewers.",
            "Do not confront the alleged person, mediate, investigate independently, or make findings about responsibility.",
            "A qualified local reviewer determines any protective steps under approved policy and with due regard for the person's preferences.",
            "Agree a safe, locally appropriate follow-up with the assigned human reviewer.",
            "Record the report and agreed actions without speculation or unnecessary personal data. Only an authorized human closes the case.",
        ),
        "owners": (
            "Designated Student Safeguarding / Harassment reviewer (confirm locally)",
            "Designated Student Safeguarding / Harassment reviewer (confirm locally)",
            "Designated Student Safeguarding / Harassment reviewer (confirm locally)",
            "Designated Student Safeguarding / Harassment reviewer (confirm locally)",
            "Assigned qualified safeguarding reviewer",
            "Qualified local safeguarding reviewer",
            "Assigned safeguarding reviewer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Immediate threat, ongoing exposure, retaliation, or disclosure of urgent danger requires prompt qualified human safeguarding response through verified local procedures."
        ,),
    },
    "scholarship_financial_aid": {
        "actions": (
            "Confirm the student's reported scholarship or aid concern",
            "Review available application and disbursement information with the student",
            "Identify the specific missing status or document without promising an outcome",
            "Refer the matter to the designated scholarship or financial-aid office",
            "Clarify any locally verified next steps or deadlines",
            "Escalate hardship or urgent risk to an authorized support reviewer",
            "Track the inquiry and communicate verified updates",
            "Document the request and outcome for human review",
        ),
        "instructions": (
            "Listen to the concern and clarify what assistance the student is seeking.",
            "Use only records the student or authorized staff can access; do not request unnecessary financial credentials.",
            "Compare the report with verified application/status information and note unknowns.",
            "Route the case to the locally designated scholarship or financial-aid office.",
            "Share only confirmed process information. Do not guarantee payment dates, eligibility, or approval.",
            "If the delay creates urgent hardship or a separate safety concern, involve the appropriate qualified human support function.",
            "The assigned office or support person should provide verified updates and record unresolved items.",
            "Record the inquiry, referral, confirmed information, and follow-up. An authorized human determines closure.",
        ),
        "owners": (
            "Scholarship / Financial Aid Office (confirm locally)",
            "Scholarship / Financial Aid Office (confirm locally)",
            "Scholarship / Financial Aid Office (confirm locally)",
            "Scholarship / Financial Aid Office (confirm locally)",
            "Assigned scholarship officer",
            "Qualified student-support reviewer",
            "Assigned scholarship officer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "A verified urgent financial hardship or newly disclosed safety concern requires qualified human review through locally available support procedures."
        ,),
    },
    "hostel_facility_management": {
        "actions": (
            "Avoid the reported facility hazard and notify the responsible local function",
            "Clarify the location, condition, and any reported exposure or injury",
            "Refer the issue to the hostel warden and qualified facilities responder",
            "Follow approved local safety instructions; do not attempt repairs or remediation",
            "Escalate any health or immediate safety concern to qualified responders",
            "Have authorized staff determine restrictions and corrective work",
            "Track the repair or safety review and inform affected residents through approved channels",
            "Document the report and leave reopening or closure to authorized staff",
        ),
        "instructions": (
            "Keep away from the reported hazard. For suspected water contamination, do not consume the suspected source pending qualified local direction.",
            "Record the location and reported facts without touching, testing, or collecting samples.",
            "Notify the locally designated hostel warden and facilities/health function.",
            "Do not perform maintenance, test water, or attempt technical remediation. Follow the approved site procedure.",
            "If someone reports exposure, illness, or immediate danger, involve qualified medical or safety responders through verified local procedures.",
            "Authorized facilities or health personnel decide any restriction, testing, repair, or safe return to use.",
            "The assigned human owner tracks progress and communicates verified instructions.",
            "Record notifications, instructions, and follow-up. Do not declare a facility or water source safe.",
        ),
        "owners": (
            "Hostel Warden / Campus Facilities & Health Officer (confirm locally)",
            "Hostel Warden / Campus Facilities & Health Officer (confirm locally)",
            "Hostel Warden / Campus Facilities & Health Officer (confirm locally)",
            "Qualified facilities or health responder",
            "Qualified local medical/safety responder",
            "Authorized facilities/health personnel",
            "Assigned facilities owner",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Reported exposure, illness, contaminated water, or immediate facility danger requires prompt qualified response through verified local procedures."
        ,),
    },
    "mental_wellness": {
        "actions": (
            "Offer a private, respectful supportive conversation",
            "Listen to the person's concerns without diagnosing",
            "Ask about immediate support needs without assuming safety",
            "Offer an optional referral to qualified wellbeing or counselling support",
            "Involve a qualified human responder if urgent safety concerns are disclosed",
            "Agree a human support contact and appropriate next step",
            "Arrange follow-up with the person's agreement where appropriate",
            "Record minimal facts and leave case closure to qualified human review",
        ),
        "instructions": (
            "Listen calmly and acknowledge the person's expressed concern without promising outcomes.",
            "Let the person describe their experience; do not label, diagnose, or dismiss it.",
            "Clarify whether there is an immediate danger or requested support. Do not infer safety from silence or limited detail.",
            "Offer, do not require, referral to a qualified counsellor or wellbeing service, using locally verified services.",
            "If immediate danger or self-harm intent is disclosed, promptly involve a qualified human responder through verified local emergency procedures.",
            "Confirm a willing, qualified human support contact and any accepted referral.",
            "Agree an appropriate follow-up; do not presume the concern is resolved.",
            "Record only necessary factual information through the approved confidential process. An authorized human determines closure.",
        ),
        "owners": (
            "Qualified wellbeing professional or designated support contact (confirm locally)",
            "Qualified wellbeing professional or designated support contact (confirm locally)",
            "Qualified wellbeing professional or designated support contact (confirm locally)",
            "Qualified counsellor / Student Wellbeing Service (if accepted; confirm locally)",
            "Qualified local emergency/wellbeing responder",
            "Assigned qualified support person",
            "Assigned qualified support person",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Immediate danger or disclosed self-harm intent requires immediate qualified human intervention through verified local emergency procedures."
        ,),
    },
    "academic_administration": {
        "actions": (
            "Acknowledge the attendance or academic-record concern",
            "Review the reported record and supporting information",
            "Clarify the specific correction or administrative request",
            "Refer the request to the authorized academic records function",
            "Provide only verified information about process and next steps",
            "Escalate any deadline-sensitive impact to the authorized academic reviewer",
            "Track the correction request and communicate verified updates",
            "Document the decision trail and confirm completion with the student",
        ),
        "instructions": (
            "Clarify the student's requested support without promising that an entry will be changed.",
            "Compare the reported discrepancy with available official records and supplied documents; note unresolved facts.",
            "Identify the date, course, attendance entry, or examination record at issue, as relevant.",
            "Route it to the locally authorized registrar, academic administration, or examination function.",
            "Explain only confirmed procedures and do not alter official records without authorization.",
            "If a confirmed deadline or access impact is urgent, refer to the designated academic decision-maker.",
            "The authorized office should track the request and share verified status.",
            "Document the request, evidence reviewed, decision, and follow-up. Do not close while a required review is pending.",
        ),
        "owners": (
            "Academic Administration / Records Office (confirm locally)",
            "Academic Administration / Records Office (confirm locally)",
            "Academic Administration / Records Office (confirm locally)",
            "Registrar / Academic Administration Office (confirm locally)",
            "Authorized academic records staff",
            "Authorized academic reviewer",
            "Assigned records officer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "A verified deadline, eligibility, or examination-access impact requiring a decision should be routed promptly to the authorized academic reviewer."
        ,),
    },
    "general_support": {
        "actions": (
            "Receive the concern respectfully and clarify the help requested",
            "Establish the reported facts and identify missing information",
            "Check whether any immediate safety concern is reported",
            "Route the matter to a qualified human reviewer for domain confirmation",
            "Do not take technical, clinical, disciplinary, or policy action without authority",
            "Follow verified local instructions if an urgent concern is identified",
            "Assign a human owner and appropriate follow-up",
            "Document the report minimally and leave closure to authorized review",
        ),
        "instructions": (
            "Listen and clarify what support the person is seeking; do not assume the incident type.",
            "Separate reported facts from uncertain or missing details.",
            "Do not assume the person is safe. Ask about urgent needs as appropriate and route any concern to a qualified human.",
            "Use the locally designated institutional reviewer to confirm the correct department and procedure.",
            "Do not issue diagnoses, technical directions, disciplinary findings, or unverified policy claims.",
            "If immediate danger is disclosed, use verified local emergency procedures and qualified responders.",
            "Confirm who will own the review and how follow-up will be handled.",
            "Record only necessary facts, uncertainty, and handoff status. A qualified local human determines closure.",
        ),
        "owners": (
            "Staff member receiving the report",
            "Qualified institutional reviewer (confirm locally)",
            "Qualified institutional reviewer (confirm locally)",
            "Qualified institutional reviewer (confirm locally)",
            "Qualified institutional reviewer (confirm locally)",
            "Qualified institutional reviewer (confirm locally)",
            "Assigned qualified human reviewer",
            "Authorized human case reviewer",
        ),
        "escalation": (
            "Any disclosed immediate danger or materially changing safety concern requires prompt qualified human response through verified local procedures."
        ,),
    },
}


def _build_eight_step_procedure(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    retrieval_data: dict[str, Any],
    generated: dict[str, Any],
) -> list[dict[str, Any]]:
    assessment = intake_data.get("assessment") or {}
    profile = str(assessment.get("domain_profile") or "general_support")
    responder = str(
        triage_data.get("first_responder_role")
        or "Qualified institutional reviewer (confirm locally)"
    )
    department = _DEPARTMENT_BY_PROFILE.get(
        profile, "Relevant institutional function designated locally"
    )
    sources = retrieval_data.get("retrieved_sections") or []
    references = "; ".join(
        f"{source.get('source_doc_id', source.get('doc_id', 'UNKNOWN'))}: "
        f"{source.get('title', 'Untitled SOP')} "
        f"({source.get('authority_status', 'Unverified Source')}; "
        f"{source.get('approval_status', 'Not Approved')})"
        for source in sources
    ) or "No relevant SOP passage retrieved; confirm locally with an authorized policy owner."
    evidence = "\n".join(
        f"{source.get('source_doc_id', source.get('doc_id', 'UNKNOWN'))}: "
        f"{source.get('retrieved_text', '')}"
        for source in sources
    )
    if sources and not any(
        source.get("is_approved_institutional_sop") is True for source in sources
    ):
        evidence = (
            "Retrieved material is synthetic, unapproved, or otherwise not validated as "
            f"institutional policy. Do not treat it as approved instructions.\n{evidence}"
        )
    if not evidence:
        evidence = (
            "No relevant SOP evidence is available. Operational guidance is provisional "
            "and requires confirmation by the authorized institutional authority."
        )

    immediate = generated.get("immediate_action") or {}
    comms = generated.get("escalation_and_communication") or {}
    raw_follow_up = generated.get("follow_up_procedure") or []
    follow_up = [raw_follow_up] if isinstance(raw_follow_up, str) else list(raw_follow_up)
    raw_notify = comms.get("whom_to_inform")
    if isinstance(raw_notify, str):
        escalation_targets = [raw_notify]
    elif isinstance(raw_notify, list):
        escalation_targets = [str(item) for item in raw_notify if str(item).strip()]
    else:
        escalation_targets = []
    escalation_targets = escalation_targets or [responder]
    escalation_required = bool(
        triage_data.get("escalation_required") or triage_data.get("imminent_danger")
    )
    escalation_state = (
        f"Required: {'Yes' if escalation_required else 'No'}; initiated: No; "
        "human handoff completed: No; responder acknowledged: No."
    )
    documentation = (
        "Record the minimum necessary factual summary, time/location if provided, "
        "actions, role-based notifications, handoff and follow-up status. Do not add "
        "speculation or unnecessary personal data. An authorized local human—not this "
        "system—may close the case under approved procedures."
    )
    details = (
        (
            "Use the institution's locally approved reporting channel. Record only "
            "facts supplied or verified by a human; do not infer missing details or "
            "include unnecessary personal data."
        ),
        (
            f"Review the submitted description, shared classification, triage indicators, "
            f"uncertainties, and missing facts. Current assessment: "
            f"{assessment.get('primary_domain', 'Not determined')} / "
            f"{assessment.get('incident_type', 'Not determined')}. This is not a diagnosis "
            "or a finding that anyone is safe."
        ),
        (
            f"{immediate.get('what_to_do', 'Seek appropriate qualified human review.')} "
            f"Avoid: {immediate.get('what_to_avoid', 'Do not take unverified or unsafe action.')}"
        ),
        (
            f"First responder: {responder}. Responsible department: {department}. "
            "Confirm the role's authority and local reporting route before operational use."
        ),
        (
            f"Evidence and source authority: {evidence} "
            "Use only verified, approved institutional passages as policy. If none are "
            "approved, treat all guidance as provisional and request qualified local confirmation."
        ),
        (
            f"{comms.get('escalation_necessary', 'Qualified human review is required.')} "
            f"Notify: {', '.join(escalation_targets)}. "
            f"Reason: {comms.get('why_notification_required', 'Qualified human review is needed.')}. "
            f"{escalation_state} This system does not initiate or complete a handoff."
        ),
        (
            " ".join(str(item) for item in follow_up)
            or "The assigned qualified human reviewer should confirm receipt, track outstanding actions, and update the case through locally approved channels."
        ),
        documentation,
    )
    reasons = (
        "A factual report supports safe routing without assumptions.",
        "A human needs to confirm facts and identify uncertainty before action.",
        "Immediate steps must be limited to the triage result and conservative safety guidance.",
        "A designated, locally authorized person must own the response.",
        "Retrieved evidence must be checked for relevance and institutional approval.",
        "Required escalation is distinct from an initiated or completed handoff.",
        "Human follow-up confirms continuity and identifies changed circumstances.",
        "Accurate, minimal records support review; only an authorized local person closes a case.",
    )
    responsible_people = (
        "Staff member receiving the report",
        responder,
        responder,
        responder,
        responder,
        responder,
        "Assigned qualified human reviewer",
        "Authorized local case reviewer",
    )
    notification_targets = (
        [responder],
        [responder],
        [responder],
        [department],
        [department],
        escalation_targets,
        ["Assigned qualified human reviewer"],
        ["Authorized local case reviewer"],
    )
    description = str(intake_data.get("normalized_description") or "").lower()
    missing_owner = (
        "does not" in description and "assign" in description
    ) or ("missing" in description and "support person" in description)
    actions = (
        "Receive and record the scenario report",
        "Assess known facts, uncertainty, and immediate safety indicators",
        "Apply the scenario-appropriate immediate actions",
        (
            "Resolve missing case ownership and confirm the responsible person"
            if missing_owner
            else "Confirm the responsible person and accountable case owner"
        ),
        "Review retrieved SOP content and verify its authority",
        "Decide and record the human escalation and handoff states",
        "Track human follow-up and any changes in risk",
        "Document actions and leave closure to an authorized human",
    )
    expected_outcomes = (
        "A documented next action or human handoff; no completion or safety outcome is presumed.",
    ) * len(_STEP_TITLES)
    escalation_conditions = (
        "Escalate through verified local procedures if immediate danger, continued exposure, "
        "or a material change in reported facts is identified.",
    ) * len(_STEP_TITLES)
    if profile == "academic_distress":
        expected_outcomes = (
            "A respectful, private first contact is established without implying a safety finding.",
            "The student's reported experience and requested support are understood without judgment or diagnosis.",
            "The academic difficulty, desired help, and any newly disclosed safety concern are clarified.",
            "The student is offered locally confirmed academic support options without promises about outcomes.",
            "The student can accept or decline an optional referral to a qualified counsellor or wellbeing service.",
            "A named human support owner and role are confirmed for the next steps.",
            "A minimal factual record is kept through the locally confirmed confidential process.",
            "A human follow-up is agreed and outstanding support needs remain visible until reviewed.",
        )
        escalation_conditions = (
            "If the student discloses immediate danger or another urgent safety concern, involve a qualified human responder immediately using verified local procedures; do not diagnose or assume the student is safe.",
        ) * len(_STEP_TITLES)
        actions = (
            "Receive the student's concern respectfully and privately",
            "Listen to the student's account without judgment",
            "Clarify academic challenges and the support requested",
            "Identify available academic support options",
            "Offer an optional referral to qualified wellbeing support",
            (
                "Resolve missing case ownership and assign a responsible human support person"
                if missing_owner
                else "Assign a responsible human support person"
            ),
            "Record support provided while maintaining confidentiality",
            "Arrange an appropriate human follow-up",
        )
        details = (
            "Provide a private opportunity to speak, acknowledge the reported academic pressure, and avoid making promises or assumptions.",
            "Allow the student to explain examination results, pressure, concentration difficulties, and family concerns at their own pace. Do not diagnose or dismiss the concern.",
            "Ask what academic challenges are most difficult and what kind of help the student wants. Clarify whether any immediate safety concern is also present without presuming an emergency or assuming safety.",
            "Discuss locally confirmed options such as faculty mentoring, study planning, academic advising, or other available academic guidance. Do not promise a particular academic outcome.",
            "If appropriate, offer—not require—a referral to a qualified counsellor or student wellbeing service. Proceed only if accepted and through locally confirmed services; do not provide clinical advice.",
            "Confirm a named, willing human support owner, such as the faculty mentor or a student support coordinator, and clarify who will coordinate any accepted referral.",
            "Record only the minimum factual information needed about the concern, support offered or accepted, assigned owner, and next step. Use the locally confirmed confidential record process.",
            "Agree an appropriate follow-up with the assigned support person, based on the student's needs and local workflow. Revisit academic support and any accepted referral without presuming resolution.",
        )
        reasons = (
            "A respectful private first contact supports clear communication.",
            "Non-judgmental listening helps the student describe their own needs without clinical assumptions.",
            "Clarifying the request supports relevant help and separates ordinary academic stress from any additional safety concern.",
            "Academic support should match the student's request and verified local options.",
            "Qualified wellbeing support can be offered without forcing a referral or making a diagnosis.",
            "A named human owner supports continuity and accountable follow-up.",
            "Minimal factual documentation supports continuity while respecting confidentiality.",
            "Follow-up checks whether offered support was accessible without declaring the case resolved.",
        )
        responsible_people = (
            "Staff member receiving the report",
            responder,
            responder,
            "Faculty Mentor / Academic Advisor (confirm locally)",
            "Qualified counsellor / Student Wellbeing Service (confirm locally)",
            "Faculty Mentor / Student Support Coordinator (confirm locally)",
            "Assigned support person",
            "Assigned support person",
        )
        notification_targets = (
            [responder],
            [responder],
            [responder],
            [department],
            ["Qualified counsellor / Student Wellbeing Service (if accepted; confirm locally)"],
            [responder],
            ["Assigned support person"],
            ["Assigned support person"],
        )
    profile_plan = _PROFILE_PROCEDURES.get(profile)
    if profile_plan:
        actions = list(profile_plan["actions"])
        details = list(profile_plan["instructions"])
        scenario_description = str(
            intake_data.get("normalized_description") or ""
        ).lower()
        if profile == "academic_distress" and missing_owner:
            actions[6] = (
                "Resolve missing case ownership by assigning a human support owner "
                "and agreeing a follow-up"
            )
        if profile == "mental_wellness" and any(
            term in scenario_description for term in ("sleep", "insomnia")
        ):
            details[1] += " Acknowledge the reported sleep concern without diagnosing."
        actions = tuple(actions)
        details = tuple(details)
        responsible_people = profile_plan["owners"]
        notification_targets = [[owner] for owner in responsible_people]
        expected_outcomes = tuple(
            f"A qualified human confirms or tracks this action: {action.lower()}."
            for action in actions
        )
        escalation_conditions = profile_plan["escalation"] * len(_STEP_TITLES)
        reasons = tuple(
            f"This action addresses the reported {assessment.get('primary_domain', 'institutional')} scenario."
            for _ in _STEP_TITLES
        )
    steps: list[dict[str, Any]] = []
    for index, title in enumerate(_STEP_TITLES):
        steps.append(
            {
                "step_number": index + 1,
                "title": title,
                "action": actions[index],
                "instructions": details[index],
                "responsible_person": responsible_people[index],
                "notify_whom": notification_targets[index],
                "expected_outcome": expected_outcomes[index],
                "escalation_condition": escalation_conditions[index],
                "reason": reasons[index],
                "sop_reference": references,
                "status": "PENDING",
            }
        )
    return steps


def run_response_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    retrieval_data: dict[str, Any],
    mock_mode: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate a dynamic 8-section operational procedure grounded in retrieved SOP passages."""
    retrieved_docs = [
        {
            "doc_id": ref["doc_id"],
            "title": ref["title"],
            "section_reference": ref["section_reference"],
            "issuing_organization": ref.get("issuing_organization", "Unavailable"),
            "publication_date": ref.get("publication_date", "Unavailable"),
            "url": ref.get("url", "Unavailable / Unverified"),
            "verification_status": ref.get("verification_status", "Unverified"),
            "score": ref.get("score", 0.0),
            "passage_id": ref.get("passage_id", ""),
            "source_doc_id": ref.get("source_doc_id", ref.get("doc_id", "")),
            "authority_status": ref.get("authority_status", "Unverified Source"),
            "approval_status": ref.get("approval_status", "Not Approved"),
            "is_approved_institutional_sop": ref.get(
                "is_approved_institutional_sop", False
            ),
            "domain_profile": ref.get("domain_profile", ""),
            "text": ref["retrieved_text"],
        }
        for ref in retrieval_data.get("retrieved_sections", [])
    ]

    llm_output = generate_operational_summary(
        scenario_id=intake_data.get("scenario_id", "SCEN-UNSPECIFIED"),
        scenario_description=intake_data.get("normalized_description", ""),
        category=intake_data.get("category", ""),
        intake_context=intake_data.get("context", {}),
        triage_result=triage_data,
        retrieved_docs=retrieved_docs,
        missing_information=retrieval_data.get("missing_information", []),
        mock_mode=mock_mode,
        model_name=model_name,
    )
    llm_output["operational_steps"] = _build_eight_step_procedure(
        intake_data=intake_data,
        triage_data=triage_data,
        retrieval_data=retrieval_data,
        generated=llm_output,
    )
    assessment = intake_data.get("assessment") or {}
    profile = str(assessment.get("domain_profile") or "general_support")
    llm_output["scenario_understanding"]["responsible_department"] = (
        _DEPARTMENT_BY_PROFILE.get(
            profile, "Relevant institutional function designated locally"
        )
    )
    llm_output["immediate_action"]["responsible_department"] = (
        llm_output["scenario_understanding"]["responsible_department"]
    )
    llm_output["generated_suggestions"] = [
        f"Step {step['step_number']}: {step['action']} - {step['instructions']}"
        for step in llm_output["operational_steps"]
    ]

    return {
        "mode_label": llm_output["mode_label"],
        "model_used": llm_output["model_used"],
        "operational_summary": llm_output["operational_summary"],
        "scenario_understanding": llm_output["scenario_understanding"],
        "immediate_action": llm_output["immediate_action"],
        "operational_steps": llm_output["operational_steps"],
        "escalation_and_communication": llm_output["escalation_and_communication"],
        "sop_references": llm_output.get(
            "sop_references",
            {
                "documents": retrieval_data.get("retrieved_sections", []),
                "missing_information": retrieval_data.get("missing_information", []),
            },
        ),
        "follow_up_procedure": llm_output["follow_up_procedure"],
        "human_review_guidance": llm_output["human_review_guidance"],
        "safety_disclaimer": llm_output.get("safety_disclaimer", SAFETY_DISCLAIMER_TEXT),
        "source_supported_information": llm_output["source_supported_information"],
        "generated_suggestions": llm_output["generated_suggestions"],
        "status": "Completed",
    }
