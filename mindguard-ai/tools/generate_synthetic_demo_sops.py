"""Generate the fictional SOP retrieval dataset and PDF bundle."""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any

from fpdf import FPDF


ROOT = Path(__file__).resolve().parents[1]
KB_PATH = ROOT / "knowledge_base" / "sample_sop.json"
OUTPUT_DIR = ROOT / "knowledge_base" / "synthetic_demo_sops"
ZIP_PATH = ROOT / "knowledge_base" / "synthetic_demo_sops.zip"
BANNER = "SYNTHETIC DEMO SOP - NOT AN APPROVED INSTITUTIONAL POLICY"
GENERIC_REPORTING = (
    "Use the institution's locally approved reporting route or speak with the "
    "responsible functional department listed here. Share only information needed "
    "to assess and route the concern. For urgent danger, use a verified local "
    "emergency pathway; do not post sensitive details in broad channels."
)
GENERIC_ESCALATION = (
    "A qualified human in the responsible function must review the report. Escalate "
    "promptly to an appropriate local safety specialist or senior reviewer when there "
    "is immediate danger, repeated concern, uncertain authority, or potential harm. "
    "Use verified local emergency channels for urgent risks. This synthetic document "
    "does not establish legal duties or substitute for approved local procedures."
)
GENERIC_FOLLOWUP = (
    "Confirm that the report reached an appropriate human reviewer. The assigned "
    "reviewer should track actions and provide a status update through locally "
    "approved channels and timelines. Route new or worsening concerns for renewed "
    "human review; close the record only under the institution's approved process."
)
GENERIC_DOCUMENTATION = (
    "Record date/time, relevant location, a concise factual description, actions "
    "taken, responsible roles notified, handoff status, and follow-up. Separate "
    "observations from unverified claims; avoid diagnoses, legal conclusions, and "
    "unnecessary personal data. Apply locally approved access and retention rules. "
    "Use fictional data only in demonstrations."
)

# Each tuple: title, category, department, first responder, purpose, scope, actions.
SOPS: list[tuple[str, str, str, str, str, str, str]] = [
    (
        "Transportation Safety", "Transportation Safety SOP",
        "Transport operations or fleet-safety function designated locally",
        "Transport coordinator, transport safety officer, or equivalent designated role",
        "Provide a cautious reporting and response path for vehicle-operation and passenger-safety concerns.",
        "Applies to reported campus or institution-related transport concerns, including suspected distracted driving; it does not replace approved vehicle or emergency procedures.",
        "Prioritize passenger safety without distracting an operator. Do not confront a driver while a vehicle is moving. Report the concern through a safe, locally approved channel and follow established dispatch or vehicle-safety procedures. If there is immediate danger, seek qualified human assistance through verified local emergency channels.",
    ),
    (
        "Academic Support", "Academic Support SOP",
        "Academic advising or student-support function designated locally",
        "Faculty mentor, academic advisor, or staff member receiving the concern",
        "Connect students facing academic pressure with practical academic support and optional qualified wellbeing support.",
        "Applies to academic stress, coursework difficulty, and requests for support; it is non-clinical and does not determine grades or accommodations.",
        "Listen respectfully and ask what academic support the student is seeking. Offer the locally approved advising, tutoring, or student-support route. Do not diagnose, promise an academic outcome, or provide clinical advice. If the student indicates immediate danger, seek qualified human support promptly.",
    ),
    (
        "Anti-Ragging and Safeguarding", "Anti-Ragging and Student Safeguarding SOP",
        "Student safeguarding or residential-life function designated locally",
        "Staff member receiving the report, with a safeguarding reviewer identified locally",
        "Support safe, confidential reporting of alleged ragging, coercion, bullying, or peer mistreatment.",
        "Applies to student-to-student conduct concerns in campus and residential settings; it does not make findings or replace approved safeguarding procedures.",
        "Attend first to immediate safety and the affected person's stated needs. Avoid confrontation, group messaging, or informal investigation. Offer a private, accessible route to the designated safeguarding reviewer, and share information only with roles needed to arrange support and review.",
    ),
    (
        "Digital Privacy", "Digital Privacy and Non-Consensual Content SOP",
        "Privacy, information-governance, or safeguarding function designated locally",
        "Staff member receiving the report or locally designated privacy reviewer",
        "Limit further exposure and route digital privacy concerns for confidential human review.",
        "Applies to suspected unauthorized disclosure of private photographs, messages, or personal information; it does not determine legal status or guarantee platform action.",
        "Do not forward, repost, download, or request copies of sensitive content. Record only minimal details needed to locate and assess the report, such as a user-provided platform or page reference when safe. Offer the locally approved privacy and support reporting route and avoid contacting alleged distributors.",
    ),
    (
        "Financial Fraud", "Financial Fraud and Payment Impersonation SOP",
        "Finance or accounts function and locally designated fraud-response reviewer",
        "Finance/accounts staff member or staff member receiving the report",
        "Route suspected fee-payment scams and institutional impersonation for timely verification and support.",
        "Applies to suspected fraudulent payment requests, unofficial links, and payment impersonation; it does not adjudicate liability or guarantee reimbursement.",
        "Pause before making any further payment or sharing credentials. Do not engage with or threaten the suspected sender. Preserve available transaction references and messages without circulating them broadly. Verify payment instructions only through an independently verified official channel and report the concern to the locally designated finance function.",
    ),
    (
        "Laboratory Chemical Safety", "Laboratory Chemical Safety SOP",
        "Laboratory safety or environmental-health function designated locally",
        "Laboratory supervisor or trained laboratory safety responder designated locally",
        "Reduce exposure risk and ensure chemical incidents are handed to qualified laboratory responders.",
        "Applies to suspected chemical spills, releases, or exposure in a laboratory; it does not provide chemical-specific cleanup or medical instructions.",
        "Do not touch, smell, identify, or attempt to clean an unknown substance. Move away from the affected area if safe, alert others without entering the hazard area, and follow posted approved laboratory procedures. Notify a trained laboratory safety responder. Any exposure concern should be referred promptly to qualified medical responders using local procedures.",
    ),
    (
        "Electrical Safety", "Electrical and Infrastructure Safety SOP",
        "Facilities or electrical-safety function designated locally",
        "Facilities staff member or qualified electrical responder designated locally",
        "Prevent contact with reported electrical hazards and route them to qualified personnel.",
        "Applies to exposed wiring, damaged electrical equipment, shocks, or suspected electrical hazards; it does not authorize inspection, isolation, or repair by unqualified people.",
        "Keep people away from the hazard if this can be done without approaching it. Do not touch wires, equipment, or an affected person who may remain in contact with an electrical source. Do not attempt repairs or switching. Seek qualified electrical and, where needed, medical responders through locally approved procedures.",
    ),
    (
        "Medical Emergency", "Medical Emergency Response SOP",
        "Medical services or event-health function designated locally",
        "Trained medical responder or event first-aid lead designated locally",
        "Ensure reported acute medical events are handed promptly to trained responders without non-clinical diagnosis.",
        "Applies to apparent illness, injury, collapse, or other urgent medical concern; it does not provide treatment instructions.",
        "Contact a trained medical responder through the locally approved process and give clear factual observations. Do not diagnose, give medication, or move the person unless directed by a qualified responder or necessary to avoid immediate danger. Remain nearby only if safe and follow the responder's instructions.",
    ),
    (
        "Anti-Harassment", "Anti-Harassment and Safeguarding SOP",
        "Student safeguarding, people-support, or harassment-review function designated locally",
        "Staff member receiving the report or locally designated safeguarding reviewer",
        "Provide a respectful, confidential route for reporting alleged harassment and obtaining support.",
        "Applies to reported unwelcome conduct affecting students or campus members; it does not make findings or promise a particular outcome.",
        "Listen without blame, avoid pressing for unnecessary detail, and ask what immediate support is needed. Explain that information will be shared only as needed for human review and support, subject to locally approved procedures. Do not mediate, investigate, or confront parties unless specifically assigned under an approved process.",
    ),
    (
        "Cybersecurity", "Cybersecurity Incident Reporting SOP",
        "Information-technology security or account-support function designated locally",
        "IT helpdesk or designated account-security responder",
        "Route suspected account compromise, phishing, or unauthorized access for qualified review.",
        "Applies to suspected institutional account or information-security incidents; it does not provide technical investigation instructions.",
        "Do not reply to suspicious messages, follow embedded links, or share passwords or verification codes. Avoid investigating or forwarding malicious content. Report through a verified IT security channel and follow approved account-security guidance supplied by qualified IT personnel.",
    ),
    (
        "Scholarship Grievance", "Scholarship and Financial Aid Grievance SOP",
        "Scholarship or financial-aid administration function designated locally",
        "Scholarship/financial-aid staff member or grievance reviewer designated locally",
        "Provide a traceable route for questions or grievances about scholarship processing and disbursement.",
        "Applies to status queries, missing or delayed disbursement reports, and administrative review requests; it does not determine eligibility or guarantee a payment date.",
        "Acknowledge the concern and collect only the reference information needed to locate the application. Check status through approved records and explain the next review step without promising an outcome. Route disputed decisions through the locally approved review or grievance channel.",
    ),
    (
        "Hostel Safety", "Hostel and Residential Safety SOP",
        "Residential-life and facilities functions designated locally",
        "Residential staff member or facilities responder designated locally",
        "Route reported hostel hazards, including concerns about water quality, for qualified local assessment.",
        "Applies to residential facility safety reports; it does not declare any water source safe or unsafe and does not replace specialist testing or local notices.",
        "Do not make assurances about water safety or conduct informal testing. Record the reported location and concern, notify the residential and facilities functions, and follow current approved notices or directions from qualified local responders. If people may be in immediate danger, escalate through verified local emergency procedures.",
    ),
    (
        "Fire Safety", "Fire Safety and Evacuation SOP",
        "Building or fire-safety function designated locally",
        "Designated building/fire-safety responder or trained staff member",
        "Direct reported fire, smoke, and alarm concerns to approved building emergency procedures and qualified responders.",
        "Applies to suspected fire, smoke, burning odor, or fire-alarm concern; it does not replace building-specific evacuation plans.",
        "Follow the building's posted, approved fire and evacuation procedure and move away from visible danger. Do not enter a smoke or fire area or attempt to fight a fire unless trained and the approved local procedure permits it. Do not re-enter until qualified responders or an authorized local role give direction.",
    ),
    (
        "Food Safety", "Food Safety and Service Concern SOP",
        "Food-service or food-safety function designated locally",
        "Food-service supervisor or qualified food-safety responder designated locally",
        "Promptly route suspected food contamination or unsafe service for qualified assessment.",
        "Applies to suspected food-quality, handling, or contamination concerns; it does not diagnose illness or establish technical handling standards.",
        "Do not serve or consume an item that is reasonably suspected to be affected. Avoid tasting or testing it. If safe, keep relevant packaging or service details available for the qualified reviewer without handling a hazard. Report the item, location, and time to the designated food-service function; refer illness concerns to qualified medical responders.",
    ),
    (
        "Student Wellbeing", "Student Wellbeing and Human Support SOP",
        "Student wellbeing or counselling function designated locally",
        "Staff member receiving the concern, with qualified wellbeing support designated locally",
        "Offer non-clinical, respectful connection to qualified student wellbeing support.",
        "Applies to emotional wellbeing concerns and requests for support; it does not diagnose, treat, or determine risk clinically.",
        "Listen calmly and without judgment, ask what support would help now, and offer connection to a qualified wellbeing professional or trusted support route. Do not diagnose or promise confidentiality beyond locally approved limits. If there is an immediate safety concern, seek qualified human or emergency support promptly.",
    ),
    (
        "Attendance Grievance", "Attendance Records and Grievance SOP",
        "Academic administration or records function designated locally",
        "Academic administrator, faculty advisor, or records staff member designated locally",
        "Provide a consistent human review path for attendance-record questions and correction requests.",
        "Applies to attendance discrepancies and administrative grievances; it does not modify records or determine eligibility automatically.",
        "Record the relevant course/session and dates using the minimum information required. Route the request to the authorized records reviewer, who should compare available records under local procedures. Do not change attendance data or promise an exception before authorized review.",
    ),
    (
        "Examination Grievance", "Examination Grievance and Review SOP",
        "Examination administration or academic records function designated locally",
        "Examination office staff member or grievance reviewer designated locally",
        "Route examination-related concerns to a human reviewer while protecting records and process integrity.",
        "Applies to examination administration, scheduling, result, or process grievances; applicable deadlines and review rights must be confirmed locally.",
        "Acknowledge the concern, record the examination and issue category, and direct the student to the locally approved review route. Preserve relevant records without altering them. Do not promise a result, waive a deadline, or disclose another student's information.",
    ),
    (
        "Infrastructure Safety", "Campus Infrastructure Safety SOP",
        "Facilities or campus-safety function designated locally",
        "Facilities staff member or qualified site-safety responder designated locally",
        "Route reports of unsafe building conditions to a qualified facilities or safety reviewer.",
        "Applies to reported structural, access, fixture, or environmental hazards; it does not authorize repairs or technical assessment by the reporter.",
        "Keep clear of an apparent hazard. If safe, discourage access without creating a new obstruction, and notify facilities with the location and observed condition. Do not inspect, test, or repair the condition. Escalate immediate danger through the locally verified emergency process.",
    ),
    (
        "Anti-Discrimination", "Anti-Discrimination and Equal-Access Concern SOP",
        "Equal-access, student-support, or safeguarding function designated locally",
        "Staff member receiving the report or designated human review contact",
        "Provide a respectful reporting and review path for alleged discrimination or unequal treatment.",
        "Applies to reports of discriminatory treatment or access barriers; it does not make legal findings or replace approved institutional review.",
        "Listen respectfully, record the concern in the reporter's own terms where practical, and ask about immediate support or access needs. Explain the locally approved review route and confidentiality limits. Do not dismiss, investigate informally, promise a finding, or retaliate against any person for raising a concern.",
    ),
    (
        "Threat Reporting", "Threat and Concerning Behaviour Reporting SOP",
        "Campus safety or safeguarding function designated locally",
        "Staff member receiving the report or locally designated safety responder",
        "Support safe reporting and qualified review of threats or concerning behaviour.",
        "Applies to reported threats or conduct that may present a safety concern; it does not assess credibility or direct a confrontation.",
        "If there may be immediate danger, move to a safer location if possible and use verified local emergency procedures. Do not confront, pursue, or investigate the person. Share concise factual observations with the designated safety or safeguarding reviewer and follow their instructions.",
    ),
    (
        "Lost Property", "Lost Property and Found Item SOP",
        "Campus services, security, or lost-property function designated locally",
        "Staff member receiving the report or lost-property custodian designated locally",
        "Support secure, privacy-conscious reporting and return of lost or found property.",
        "Applies to ordinary lost and found items; suspected hazardous, sensitive, or dangerous items require qualified local review.",
        "Record a neutral description, last known location, and time. Do not inspect personal contents or publish identifying details. Secure an item only under the locally approved process; if it appears hazardous or suspicious, do not handle it and contact the designated safety responder.",
    ),
    (
        "Library Management", "Library Service and Records SOP",
        "Library services function designated locally",
        "Librarian or library staff member receiving the concern",
        "Route library access, circulation, space-use, and service concerns for timely human handling.",
        "Applies to routine library service and facility matters; borrowing and account records remain subject to locally approved privacy and access rules.",
        "Clarify the service issue and relevant item or transaction reference without requesting unnecessary personal information. Route account or circulation discrepancies to authorized library staff. Do not disclose a patron's borrowing history or impose an unapproved fee or restriction.",
    ),
    (
        "IT Helpdesk", "IT Helpdesk and User Support SOP",
        "Information-technology support function designated locally",
        "IT helpdesk staff member or assigned support technician",
        "Provide a clear intake, triage, and follow-up path for routine technology support requests.",
        "Applies to approved campus IT accounts, devices, software, and network service requests; it does not authorize access to private data or unapproved remote control.",
        "Collect a concise issue description, affected service, and non-sensitive troubleshooting context. Never ask a user to send a password, authentication code, or private key. Route suspected security incidents to the designated security function and provide only support steps approved by IT.",
    ),
    (
        "Event Safety", "Event and Crowd Safety SOP",
        "Event organizer and venue-safety functions designated locally",
        "Event lead, venue staff member, or trained safety responder designated locally",
        "Route event-related hazards and safety concerns to responsible human organizers and qualified responders.",
        "Applies to campus events and gatherings; event-specific capacities, routes, and emergency arrangements must be confirmed through approved local plans.",
        "Pause or adapt activity when a credible immediate hazard is reported, if this can be done safely and within the responder's role. Keep communication clear, avoid directing people into a hazard, and notify the event lead or venue-safety responder. Follow the venue's approved emergency plan for urgent risks.",
    ),
    (
        "Laboratory Equipment Safety", "Laboratory Equipment Safety and Maintenance SOP",
        "Laboratory operations or equipment-safety function designated locally",
        "Laboratory supervisor or qualified equipment technician designated locally",
        "Prevent continued use of potentially unsafe laboratory equipment until qualified review.",
        "Applies to damaged, malfunctioning, or unexpectedly operating laboratory equipment; it does not authorize repair, bypass, or technical testing by unqualified people.",
        "Stop using equipment if it appears unsafe and do not bypass guards, interlocks, or other protective features. Keep others clear where appropriate and report the equipment identity and observed issue to laboratory staff. Only qualified, authorized personnel may inspect, service, and return equipment to use under approved local procedures.",
    ),
]

PROFILES = {
    1: "transportation_safety",
    2: "general_support",
    3: "general_support",
    4: "digital_privacy",
    5: "financial_fraud_response",
    6: "laboratory_chemical_incident",
    7: "electrical_infrastructure",
    8: "medical_emergency",
    9: "student_safeguarding",
    10: "cybersecurity",
    11: "scholarship_financial_aid",
    12: "general_support",
    13: "fire_safety_incident",
    14: "general_support",
    15: "general_support",
    16: "general_support",
    17: "general_support",
    18: "general_support",
    19: "general_support",
    20: "student_safeguarding",
    21: "general_support",
    22: "general_support",
    23: "general_support",
    24: "general_support",
    25: "general_support",
}

SEARCH_TERMS = {
    1: ("transport safety", "passenger safety", "driver safety", "distracted driving"),
    2: ("academic stress", "academic support", "academic advising"),
    3: ("ragging", "student safeguarding", "protective separation", "first-year juniors", "embarrassing activities"),
    4: ("digital privacy", "private photographs", "unauthorized disclosure"),
    5: ("financial fraud", "payment scam", "transaction receipt"),
    6: ("chemical spill", "chemical exposure", "laboratory safety"),
    7: ("electrical hazard", "electrical safety", "exposed wiring"),
    8: ("medical emergency response", "emergency medical response", "first aid", "collapse", "unconscious", "sports event"),
    9: ("harassment", "student safeguarding", "anti-harassment"),
    10: ("cybersecurity incident", "unauthorized access", "phishing"),
    11: ("scholarship", "financial aid", "grant disbursement"),
    12: ("hostel safety", "water contamination", "residential safety"),
    13: ("fire safety", "fire evacuation", "fire alarm"),
    14: ("food safety", "suspected food contamination"),
    15: ("student wellbeing", "mental wellness", "emotional wellbeing"),
    16: ("attendance correction", "attendance grievance", "academic administration"),
    17: ("examination grievance", "examination review", "internal marks calculation", "grade sheet"),
    18: ("infrastructure safety", "facilities safety", "staircase railing", "damaged and loose"),
    19: ("discrimination", "equal access"),
    20: ("threat reporting", "safeguarding", "concerning behaviour", "repeated threatening messages"),
    21: ("lost property", "found item"),
    22: ("library management", "library services", "circulation"),
    23: ("IT helpdesk", "IT support", "user support", "learning management system", "assignment deadlines"),
    24: ("event safety", "crowd safety", "venue safety"),
    25: ("laboratory equipment safety", "laboratory equipment", "equipment maintenance"),
}


def build_documents() -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for number, row in enumerate(SOPS, start=1):
        title, category, department, responder, purpose, scope, actions = row
        sop_id = f"MG-SYN-{number:02d}"
        sections = {
            "sop_id": sop_id,
            "sop_title": title,
            "document_category": category,
            "purpose": purpose,
            "scope": scope,
            "responsible_department": f"{department} (confirm the applicable local function before use).",
            "first_responder": f"{responder}.",
            "reporting_procedure": GENERIC_REPORTING,
            "immediate_actions": actions,
            "human_escalation_requirements": GENERIC_ESCALATION,
            "follow_up_procedure": GENERIC_FOLLOWUP,
            "documentation_requirements": GENERIC_DOCUMENTATION,
            "review_approval_status": (
                "SYNTHETIC DEMO ONLY; not reviewed, approved, adopted, or legally "
                "authoritative. Qualified institutional review and local procedure "
                "confirmation are required before any operational use."
            ),
        }
        document_text = "\n".join(
            [
                BANNER,
                f"SOP ID: {sop_id}",
                f"SOP title: {sections['sop_title']}",
                f"Document category: {sections['document_category']}",
                f"Purpose: {sections['purpose']}",
                f"Scope: {sections['scope']}",
                f"Responsible department: {sections['responsible_department']}",
                f"First responder: {sections['first_responder']}",
                f"Reporting procedure: {sections['reporting_procedure']}",
                f"Immediate actions: {sections['immediate_actions']}",
                f"Human escalation requirements: {sections['human_escalation_requirements']}",
                f"Follow-up procedure: {sections['follow_up_procedure']}",
                f"Documentation requirements: {sections['documentation_requirements']}",
                f"Review and approval status: {sections['review_approval_status']}",
            ]
        )
        search_text = re.sub(
            r"\s+",
            " ",
            document_text.replace("\n", " | ").replace(".", "").replace("?", "").replace("!", ""),
        )
        search_text += f" | Retrieval keywords: {', '.join(SEARCH_TERMS[number])}"
        documents.append(
            {
                "doc_id": sop_id,
                **sections,
                "title": title,
                "issuing_organization": "MindGuard AI Synthetic Demonstration Dataset (fictional; no institutional issuer)",
                "publication_date": "2026-12-16 (synthetic generation date; not an approval date)",
                "section_reference": f"{sop_id} - complete synthetic demo document",
                "url": "Not applicable - local synthetic demonstration artifact",
                "verification_status": "Fictional Demonstration Sample",
                "approval_status": "Not Approved",
                "is_approved_institutional_sop": False,
                "domain_profile": PROFILES[number],
                "category": category,
                "search_terms": list(SEARCH_TERMS[number]),
                "document_text": document_text,
                "text": search_text,
            }
        )
    return documents


def validate_documents(documents: list[dict[str, Any]]) -> None:
    required_fields = {
        "doc_id", "title", "issuing_organization", "publication_date",
        "section_reference", "url", "verification_status", "approval_status",
        "category", "text",
    }
    expected_sections = (
        "sop_id", "sop_title", "document_category", "purpose", "scope",
        "responsible_department", "first_responder", "reporting_procedure",
        "immediate_actions", "human_escalation_requirements", "follow_up_procedure",
        "documentation_requirements", "review_approval_status",
    )
    if len(documents) != 25:
        raise ValueError(f"Expected 25 SOP documents, found {len(documents)}.")
    for document in documents:
        missing = required_fields - document.keys()
        if missing:
            raise ValueError(f"{document['doc_id']} is missing KB fields: {sorted(missing)}")
        text = document["document_text"]
        if BANNER not in text or any(section not in document for section in expected_sections):
            raise ValueError(f"{document['doc_id']} is missing a required document section.")
        if document["approval_status"] != "Not Approved" or document["is_approved_institutional_sop"]:
            raise ValueError(f"{document['doc_id']} must remain explicitly unapproved.")


class SOPPDF(FPDF):
    def __init__(self, sop_id: str) -> None:
        super().__init__()
        self.sop_id = sop_id

    def header(self) -> None:
        self.set_text_color(165, 30, 30)
        self.set_font("Helvetica", "B", 9)
        self.multi_cell(0, 5, BANNER, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(35, 40, 65)
        self.set_font("Helvetica", "", 8)
        self.cell(0, 5, self.sop_id, new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, f"Synthetic demo - not approved | Page {self.page_no()}", align="C")


def write_pdf(document: dict[str, Any], output_path: Path) -> None:
    pdf = SOPPDF(document["sop_id"])
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_text_color(30, 35, 66)
    pdf.multi_cell(0, 8, document["title"], new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)
    for line in document["document_text"].splitlines():
        if line.startswith(BANNER):
            continue
        label, separator, value = line.partition(": ")
        if separator:
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(35, 45, 80)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5, label, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(35, 35, 35)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5, value, new_x="LMARGIN", new_y="NEXT")
        else:
            pdf.set_font("Helvetica", "", 9)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5, line, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
    pdf.output(str(output_path))


def main() -> None:
    documents = build_documents()
    validate_documents(documents)

    existing = json.loads(KB_PATH.read_text(encoding="utf-8"))
    generated_by_id = {document["doc_id"]: document for document in documents}
    existing_by_id = {document.get("doc_id"): document for document in existing}
    replacements: dict[str, dict[str, Any]] = {}
    for document in documents:
        if document["doc_id"] in existing_by_id:
            current = existing_by_id[document["doc_id"]]
            if current == document:
                continue
            current_without_search_text = {key: value for key, value in current.items() if key != "text"}
            document_without_search_text = {key: value for key, value in document.items() if key != "text"}
            if current_without_search_text == document_without_search_text:
                replacements[document["doc_id"]] = document
            else:
                raise ValueError(f"Refusing to overwrite conflicting SOP ID {document['doc_id']}.")
    additions = [document for document in documents if document["doc_id"] not in existing_by_id]
    if additions or replacements:
        updated_existing = [
            replacements.get(document.get("doc_id"), document)
            for document in existing
        ]
        KB_PATH.write_text(
            json.dumps(updated_existing + additions, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_paths: list[Path] = []
    for document in documents:
        slug = re.sub(r"[^a-z0-9]+", "-", document["title"].lower()).strip("-")
        output_path = OUTPUT_DIR / f"{document['sop_id'].lower()}_{slug}.pdf"
        write_pdf(document, output_path)
        pdf_paths.append(output_path)

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for pdf_path in pdf_paths:
            bundle.write(pdf_path, arcname=pdf_path.name)

    print(
        f"Integrated {len(additions)} and refreshed {len(replacements)} synthetic SOP "
        f"entries in {KB_PATH}."
    )
    print(f"Generated {len(pdf_paths)} PDFs in {OUTPUT_DIR}.")
    print(f"Created {ZIP_PATH}.")


if __name__ == "__main__":
    main()
