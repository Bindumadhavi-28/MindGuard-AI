"""PDF report exporter for MindGuard AI synthetic scenario assessments."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _clean_pdf_text(text: Any) -> str:
    """Normalize arbitrary text into clean Latin-1 compatible prose for FPDF core fonts."""
    raw = str(text or "")
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2022": "*",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a7": "Sec.",
        "\u2026": "...",
    }
    for src, dst in replacements.items():
        raw = raw.replace(src, dst)
    return raw.encode("latin-1", errors="replace").decode("latin-1")


class _MindGuardPDF(FPDF):
    def header(self) -> None:
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(30, 35, 66)
        self.cell(
            self.epw,
            7,
            "MindGuard AI - Synthetic Scenario Operational Procedure Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_x(self.l_margin)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(93, 100, 136)
        self.cell(
            self.epw,
            5,
            "Decision-Support Prototype Only (Synthetic Data) | Qualified Human Review Mandatory",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(2)

    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(110, 115, 140)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def _section_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_x(pdf.l_margin)
    pdf.set_fill_color(238, 240, 250)
    pdf.set_text_color(30, 35, 66)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(
        pdf.epw,
        7,
        _clean_pdf_text(title),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
    )
    pdf.ln(1)


def _body_line(pdf: FPDF, label: str, value: Any) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_text_color(30, 35, 66)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        pdf.epw,
        5,
        _clean_pdf_text(f"{label}: {value}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )


def _bullet_line(pdf: FPDF, text: str) -> None:
    pdf.set_x(pdf.l_margin)
    pdf.set_text_color(30, 35, 66)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        pdf.epw,
        5,
        _clean_pdf_text(f"  * {text}"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )


def generate_assessment_pdf(
    assessment_result: dict[str, Any],
    case_record: dict[str, Any] | None = None,
) -> bytes:
    """Render a downloadable PDF report for one MindGuard AI scenario assessment."""
    final = assessment_result.get("final") or {}
    intake = assessment_result.get("intake") or {}
    proc = final.get("operational_procedure") or {}
    sec1 = proc.get("1_scenario_understanding") or {}
    sec2 = proc.get("2_immediate_action") or {}
    sec3 = proc.get("3_step_by_step_procedure") or []
    sec4 = proc.get("4_escalation_and_communication") or {}
    sec5 = proc.get("5_sop_references") or {}
    sec6 = proc.get("6_follow_up_procedure") or []
    sec7 = proc.get("7_human_review") or {}
    rec = case_record or {}

    pdf = _MindGuardPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # 1. Scenario Details
    _section_heading(pdf, "1. Scenario Details & Understanding")
    _body_line(pdf, "Scenario ID", final.get("scenario_id", "Unknown"))
    _body_line(pdf, "Generated At", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"))
    _body_line(pdf, "Execution Mode", final.get("mode_label", "Mock Mode"))
    _body_line(pdf, "Category", sec1.get("scenario_category", final.get("category", "")))
    _body_line(pdf, "Primary Setting", sec1.get("primary_setting", "Campus / Institutional Environment"))
    _body_line(pdf, "Affected People", ", ".join(sec1.get("affected_people") or ["Affected Campus Member"]))
    _body_line(pdf, "Concern Nature", sec1.get("concern_nature", ""))
    _body_line(pdf, "Submitted Scenario", intake.get("normalized_description", sec1.get("scenario_summary", "")))
    for concern in sec1.get("identified_concerns", []):
        _bullet_line(pdf, concern)

    # 2. Immediate Action
    _section_heading(pdf, "2. Immediate Action")
    _body_line(pdf, "Who Should Respond First", sec2.get("first_responder", ""))
    _body_line(pdf, "What That Person Should Do", sec2.get("what_to_do", ""))
    _body_line(pdf, "What to Avoid", sec2.get("what_to_avoid", ""))
    _body_line(pdf, "Immediate Support Required", sec2.get("immediate_support_required", ""))

    # 3. Generated Step-by-Step Operational Procedure
    _section_heading(pdf, "3. Dynamic Step-by-Step Operational Procedure")
    for step in sec3:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.multi_cell(
            pdf.epw,
            5,
            _clean_pdf_text(f"Step {step.get('step_number')}: {step.get('action')}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        _body_line(pdf, "  Responsible Person", step.get("responsible_person", ""))
        _body_line(pdf, "  Detailed Action", step.get("instructions", ""))
        _body_line(pdf, "  Person / Team to Inform", step.get("notify_whom", ""))
        _body_line(pdf, "  Expected Outcome", step.get("expected_outcome", ""))
        _body_line(pdf, "  Escalation Condition", step.get("escalation_condition", ""))
        pdf.ln(1)

    # 4. Escalation & Communication
    _section_heading(pdf, "4. Escalation & Communication")
    _body_line(pdf, "When Escalation Is Necessary", sec4.get("escalation_necessary", ""))
    for target in sec4.get("whom_to_inform", []):
        _bullet_line(pdf, target)
    _body_line(pdf, "Why Notification Is Required", sec4.get("why_notification_required", ""))
    _body_line(pdf, "Emergency Action", sec4.get("emergency_action", ""))

    # 5. SOP References & Missing Policies
    _section_heading(pdf, "5. SOP References & Identified Missing Policies")
    refs = final.get("retrieved_sections") or sec5.get("documents") or []
    if refs:
        for ref in refs:
            _body_line(
                pdf,
                f"[{ref.get('doc_id')}] {ref.get('title')}",
                f"{ref.get('verification_status')} | {ref.get('issuing_organization')} ({ref.get('publication_date')}) | {ref.get('section_reference')} | URL: {ref.get('url')}",
            )
    else:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(
            pdf.epw,
            5,
            "No matching SOP passages exceeded the retrieval threshold.",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    missing_info = final.get("missing_information") or sec5.get("missing_information") or []
    if missing_info:
        pdf.ln(1)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(
            pdf.epw,
            5,
            "Missing Institutional Policies / KB Gaps:",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        for gap in missing_info:
            _bullet_line(pdf, gap)

    # 6. Follow-Up Actions
    _section_heading(pdf, "6. Recommended Follow-Up Actions")
    for idx, f_item in enumerate(sec6, start=1):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(
            pdf.epw,
            5,
            _clean_pdf_text(f"  {idx}. {f_item}"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    # 7. Human Review, Completeness & Case Status
    _section_heading(pdf, "7. Human Review Status & Follow-Up Tracking")
    _body_line(pdf, "Human Review Required", sec7.get("human_review_required", final.get("human_review_required", "Yes")))
    _body_line(pdf, "Current Case Status", rec.get("case_status", final.get("case_status", "Pending")))
    _body_line(pdf, "Assigned Support Person", rec.get("assigned_support_person") or "Unassigned")
    _body_line(
        pdf,
        "Escalation Required",
        "Yes" if rec.get("requires_escalation", final.get("requires_escalation", False)) else "No",
    )
    _body_line(pdf, "Escalation Initiated", rec.get("escalation_initiated", "Not Recorded"))
    _body_line(pdf, "Human Handoff Completed", rec.get("human_handoff_completed", "Not Recorded"))
    _body_line(pdf, "Handoff Recipient / Authorized Role", rec.get("handoff_recipient") or "Not Recorded")
    _body_line(pdf, "Handoff Timestamp", rec.get("handoff_timestamp") or "Not Recorded")
    _body_line(pdf, "Handoff Channel", rec.get("handoff_channel") or "Not Recorded")
    _body_line(pdf, "Receiving Responder Acknowledged", rec.get("handoff_acknowledged", "No"))
    _body_line(pdf, "24-Hour Follow-up Status", rec.get("followup_24h_status", "Pending"))
    _body_line(pdf, "7-Day Follow-up Status", rec.get("followup_7d_status", "Pending"))
    _body_line(pdf, "Human Review Completed", rec.get("human_review_completed", "No"))
    _body_line(pdf, "Completeness Check Passed", "Yes" if final.get("completeness_passed", True) else "Flagged")
    _body_line(pdf, "SOP Grounding Validated", "Yes" if final.get("grounding_validated", False) else "Human Confirmation Required")
    if rec.get("escalation_details"):
        _body_line(pdf, "Escalation / Handoff Documentation", rec["escalation_details"])
    _body_line(pdf, "Reason for Human Review", final.get("reason_for_human_review", ""))

    # 8. Mandatory Safety Disclaimer
    _section_heading(pdf, "8. Safety Disclaimer")
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 9)
    pdf.multi_cell(
        pdf.epw,
        5,
        _clean_pdf_text(final.get("disclaimer", "")),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    raw_bytes = pdf.output()
    return bytes(raw_bytes)
