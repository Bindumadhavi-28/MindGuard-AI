"""MindGuard AI — Mental Wellness Crisis Response SOP Pipeline (Streamlit Dashboard)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from agents.intake_agent import generate_scenario_id
from services.audit_service import (
    audit_logs_dataframe,
    load_audit_logs,
    load_scenarios,
    scenarios_dataframe,
    update_case_resolution,
)
from services.audit_service import load_saved_assessment_result
from services.export_service import generate_assessment_pdf
from services.llm_service import LLMServiceError, resolve_groq_api_key
from services.retrieval_service import load_sop_documents, parse_uploaded_document, search_sop_documents
from services.workflow_service import ensure_final_json, execute_mindguard_workflow

APP_DIR = Path(__file__).resolve().parent
KB_PATH = APP_DIR / "knowledge_base" / "sample_sop.json"
DATA_DIR = Path(os.getenv("MINDGUARD_DATA_DIR") or (APP_DIR / "data"))

st.set_page_config(
    page_title="MindGuard AI — Crisis Response SOP Pipeline",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Enterprise Lavender / Dark-Indigo Theme CSS
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #f4f5fc 0%, #eef0fa 100%);
        color: #1e2342;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #252354 0%, #17153a 100%);
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] .stRadio > div {
        gap: 6px;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 8px 12px;
        border-radius: 10px;
        transition: background 0.15s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(255, 255, 255, 0.1);
    }
    .mg-header {
        background: #ffffff;
        border: 1px solid #e2e6f3;
        border-radius: 16px;
        padding: 18px 24px;
        margin-bottom: 18px;
        box-shadow: 0 4px 16px rgba(30, 35, 66, 0.05);
    }
    .mg-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1e2342;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .mg-subtitle {
        font-size: 0.94rem;
        color: #5d6488;
        margin: 4px 0 0 0;
    }
    .mg-card {
        background: #ffffff;
        border: 1px solid #e2e6f3;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 14px;
        box-shadow: 0 3px 12px rgba(30, 35, 66, 0.04);
    }
    .mg-kpi {
        border-radius: 14px;
        padding: 16px 18px;
        border: 1px solid #e2e6f3;
        box-shadow: 0 2px 10px rgba(30, 35, 66, 0.04);
    }
    .mg-kpi-blue { background: linear-gradient(135deg, #eef2ff 0%, #ffffff 80%); }
    .mg-kpi-amber { background: linear-gradient(135deg, #fff5e8 0%, #ffffff 80%); }
    .mg-kpi-purple { background: linear-gradient(135deg, #f3efff 0%, #ffffff 80%); }
    .mg-kpi-green { background: linear-gradient(135deg, #e8f8ef 0%, #ffffff 80%); }
    .mg-kpi-label { font-size: 0.82rem; font-weight: 600; color: #5d6488; }
    .mg-kpi-value { font-size: 1.85rem; font-weight: 800; color: #1e2342; margin-top: 4px; }
    .mg-disclaimer {
        background: #f3f1ff;
        border: 1px solid #d5d0fb;
        border-left: 5px solid #5b54d6;
        border-radius: 12px;
        padding: 14px 18px;
        color: #272b4d;
        font-size: 0.9rem;
        margin: 12px 0;
    }
    .mg-emergency {
        background: #fef2f2;
        border: 1px solid #fca5a5;
        border-left: 6px solid #dc2626;
        border-radius: 12px;
        padding: 16px 18px;
        color: #991b1b;
        font-weight: 600;
        margin: 12px 0;
    }
    .mg-badge-sim {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .mg-badge-live {
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        border: 1px solid #86efac;
        border-radius: 999px;
        padding: 3px 10px;
        font-size: 0.76rem;
        font-weight: 700;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #5b54d6 0%, #4338ca 100%);
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Session State Initialization (Mock Mode enabled by default)
if "mock_mode" not in st.session_state:
    st.session_state.mock_mode = True
if "scenario_id" not in st.session_state:
    st.session_state.scenario_id = generate_scenario_id()
if "scenario_desc" not in st.session_state:
    st.session_state.scenario_desc = ""
if "scenario_notes" not in st.session_state:
    st.session_state.scenario_notes = ""
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = []
if "llm_error" not in st.session_state:
    st.session_state.llm_error = ""
# Sidebar Navigation & Mock Mode Indicator
with st.sidebar:
    st.markdown("### 🛡️ MindGuard AI")
    st.caption("Mental Wellness Crisis Response SOP Pipeline")
    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Scenario Assessment",
            "AI Agent Workflow",
            "SOP Knowledge Base",
            "Audit Logs",
            "Project Information",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("#### Execution Mode")
    mock_toggle = st.toggle(
        "Mock Mode (Default, No API Key)",
        value=st.session_state.mock_mode,
        help="Mock Mode runs deterministically offline. Disable to use optional Groq LLM via GROQ_API_KEY.",
    )
    st.session_state.mock_mode = mock_toggle

    if st.session_state.mock_mode:
        st.success("Mock Mode: ACTIVE (Simulated, Zero Credentials)")
    else:
        has_key = bool(resolve_groq_api_key())
        if has_key:
            st.info("LLM Mode: Groq API Configured")
        else:
            st.warning("LLM Mode selected, but GROQ_API_KEY not found in env/secrets.")

    st.divider()
    st.caption("Synthetic scenarios only. Decision-support prototype — human review required.")

# Header Banner
st.markdown(
    """
    <div class="mg-header">
        <p class="mg-title">MindGuard AI</p>
        <p class="mg-subtitle">Mental Wellness Crisis Response SOP Pipeline &bull; Decision-Support Prototype (Synthetic Data Only)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_disclaimer_box() -> None:
    st.markdown(
        """
        <div class="mg-disclaimer">
            <strong>Safety &amp; Clinical Boundary Disclaimer:</strong> This application is a fictional-scenario
            decision-support prototype only. It <strong>does not</strong> diagnose medical or psychological conditions,
            replace qualified mental health professionals, determine that a person is safe, or autonomously handle
            real emergencies. Qualified human review is required for all safety-related and uncertain cases.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_case_resolution_panel(scenarios: list[dict], default_scenario_id: str | None = None, key_prefix: str = "dash") -> None:
    """Render backend-validated human review, follow-up tracking, & case resolution controls."""
    if not scenarios:
        return

    st.subheader("Human Review & Case Resolution")
    id_options = [s["scenario_id"] for s in reversed(scenarios)]
    select_key = f"{key_prefix}_select_case"
    if select_key not in st.session_state or st.session_state[select_key] not in id_options:
        st.session_state[select_key] = default_scenario_id if default_scenario_id in id_options else id_options[0]

    selected_id = st.selectbox(
        "Select Case to Review / Resolve",
        options=id_options,
        key=select_key,
    )
    record = next(s for s in scenarios if s["scenario_id"] == selected_id)
    followup_opts = ["Pending", "Scheduled", "Completed", "Escalated", "Not Applicable"]
    escalation_state_opts = ["Not Recorded", "No", "Yes"]
    f24_val = record.get("followup_24h_status", "Pending")
    f7_val = record.get("followup_7d_status", "Pending")
    requires_escalation = bool(record.get("requires_escalation") or record.get("imminent_danger"))

    st.caption(
        f"Active Case: **{selected_id}** | Category: **{record.get('category', '')}** | "
        f"Current Backend Status: **{record.get('case_status', 'Pending')}** | "
        f"Escalation Required: **{'Yes' if requires_escalation else 'No'}** | "
        f"Escalation Initiated: **{record.get('escalation_initiated', 'Not Recorded')}** | "
        f"Human Handoff Completed: **{record.get('human_handoff_completed', 'Not Recorded')}**"
    )

    with st.form(f"{key_prefix}_resolution_form_{selected_id}"):
        c1, c2 = st.columns(2)
        assigned_person = c1.text_input(
            "Assigned Support Person *",
            value=record.get("assigned_support_person", ""),
            placeholder="e.g., Dr. Meera Nair (Duty Counsellor)",
            key=f"{key_prefix}_person_{selected_id}",
        )
        escalation_initiated = c2.selectbox(
            "Escalation Initiated",
            options=escalation_state_opts,
            index=(
                escalation_state_opts.index(record.get("escalation_initiated"))
                if record.get("escalation_initiated") in escalation_state_opts
                else 0
            ),
            key=f"{key_prefix}_escalation_initiated_{selected_id}",
        )
        c3, c4 = st.columns(2)
        human_handoff_completed = c3.selectbox(
            "Human Handoff Completed",
            options=escalation_state_opts,
            index=(
                escalation_state_opts.index(record.get("human_handoff_completed"))
                if record.get("human_handoff_completed") in escalation_state_opts
                else 0
            ),
            key=f"{key_prefix}_handoff_completed_{selected_id}",
        )
        handoff_acknowledged = c4.selectbox(
            "Receiving Responder Acknowledged",
            options=["No", "Yes"],
            index=1 if record.get("handoff_acknowledged") == "Yes" else 0,
            key=f"{key_prefix}_handoff_acknowledged_{selected_id}",
        )
        human_review_done = c3.selectbox(
            "Qualified Human Review Completed *",
            options=["No", "Yes"],
            index=1 if record.get("human_review_completed") == "Yes" else 0,
            key=f"{key_prefix}_rev_{selected_id}",
        )
        reviewer_identity = c3.text_input(
            "Reviewer Identity *",
            value=record.get("reviewer_identity", ""),
            placeholder="Name or institutional identifier",
            key=f"{key_prefix}_reviewer_{selected_id}",
        )
        reviewer_authority = c4.text_input(
            "Reviewer Authority / Role *",
            value=record.get("reviewer_authority", ""),
            placeholder="Authorized role responsible for this review",
            key=f"{key_prefix}_authority_{selected_id}",
        )
        requested_status = c4.selectbox(
            "Target Case Status",
            options=["Keep Open / Pending", "Resolved"],
            index=1 if record.get("case_status") == "Resolved" else 0,
            key=f"{key_prefix}_status_{selected_id}",
        )
        c5, c6 = st.columns(2)
        followup_24h = c5.selectbox(
            "24-Hour Follow-up Status",
            options=followup_opts,
            index=followup_opts.index(f24_val) if f24_val in followup_opts else 0,
            key=f"{key_prefix}_f24_{selected_id}",
        )
        followup_7d = c6.selectbox(
            "7-Day Follow-up Status",
            options=followup_opts,
            index=followup_opts.index(f7_val) if f7_val in followup_opts else 0,
            key=f"{key_prefix}_f7_{selected_id}",
        )
        c7, c8 = st.columns(2)
        handoff_recipient = c7.text_input(
            "Handoff Recipient / Authorized Role",
            value=record.get("handoff_recipient", ""),
            placeholder="Receiving responder's identity or role",
            key=f"{key_prefix}_handoff_recipient_{selected_id}",
        )
        handoff_timestamp = c8.text_input(
            "Handoff Date & Time (ISO-8601)",
            value=record.get("handoff_timestamp", ""),
            placeholder="2026-12-16T10:20:00+05:30",
            key=f"{key_prefix}_handoff_timestamp_{selected_id}",
        )
        handoff_channel = st.text_input(
            "Handoff Communication Channel",
            value=record.get("handoff_channel", ""),
            placeholder="Locally verified channel used",
            key=f"{key_prefix}_handoff_channel_{selected_id}",
        )
        escalation_details = st.text_area(
            "Escalation Initiation / Handoff Documentation",
            value=record.get("escalation_details", ""),
            placeholder="Record the action and, for completed handoff, the receiving responder's confirmation.",
            key=f"{key_prefix}_details_{selected_id}",
        )
        review_documentation = st.text_area(
            "Human Review Documentation *",
            value=record.get("review_documentation", ""),
            placeholder="Record the review performed, facts checked, authority, and remaining limitations.",
            key=f"{key_prefix}_review_notes_{selected_id}",
        )
        resolution_documentation = st.text_area(
            "Resolution Documentation *",
            value=record.get("resolution_documentation", ""),
            placeholder="Record the outcome, evidence of follow-up, and any remaining actions.",
            key=f"{key_prefix}_resolution_notes_{selected_id}",
        )
        save_btn = st.form_submit_button(f"Validate & Update Case ({selected_id})", type="primary")

    if save_btn:
        target = "Resolved" if requested_status == "Resolved" else "Pending"
        mode_str = "Mock" if st.session_state.mock_mode else "LLM"
        outcome = update_case_resolution(
            DATA_DIR,
            scenario_id=selected_id,
            escalated=human_handoff_completed,
            escalation_details=escalation_details,
            assigned_support_person=assigned_person,
            human_review_completed=human_review_done,
            requested_status=target,
            followup_24h_status=followup_24h,
            followup_7d_status=followup_7d,
            escalation_initiated=escalation_initiated,
            human_handoff_completed=human_handoff_completed,
            handoff_recipient=handoff_recipient,
            handoff_timestamp=handoff_timestamp,
            handoff_channel=handoff_channel,
            handoff_acknowledged=handoff_acknowledged,
            reviewer_identity=reviewer_identity,
            reviewer_authority=reviewer_authority,
            review_documentation=review_documentation,
            resolution_documentation=resolution_documentation,
            mode=mode_str,
        )
        validation = outcome["validation"]
        updated_record = outcome["record"]
        if outcome["escalation_initiation_rejected"] or outcome["handoff_completion_rejected"]:
            rejected_errors = validation.get("handoff_validation_errors", [])
            st.error(
                "The requested escalation state was not recorded. "
                f"Backend status remains **{updated_record['case_status']}**.\n\n"
                + "\n".join(f"- {message}" for message in rejected_errors)
            )
        elif target == "Resolved" and not validation["valid_for_closure"]:
            bullet_list = "\n".join(f"- {msg}" for msg in validation["validation_errors"])
            st.error(
                f"Cannot mark **{selected_id}** as **Resolved**. "
                f"Backend status remains **{updated_record['case_status']}**.\n\n"
                f"**Missing / incomplete requirements:**\n{bullet_list}"
            )
        else:
            for pfx in ("assess", "dash"):
                for fld in (
                    "person",
                    "rev",
                    "status",
                    "f24",
                    "f7",
                    "details",
                    "reviewer",
                    "authority",
                    "review_notes",
                    "resolution_notes",
                    "escalation_initiated",
                    "handoff_completed",
                    "handoff_acknowledged",
                    "handoff_recipient",
                    "handoff_timestamp",
                    "handoff_channel",
                ):
                    st.session_state.pop(f"{pfx}_{fld}_{selected_id}", None)
            st.success(f"Updated **{selected_id}** — Backend Case Status: **{updated_record['case_status']}**")
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 1: DASHBOARD
# ---------------------------------------------------------------------------
if page == "Dashboard":
    scenarios = load_scenarios(DATA_DIR)
    audit_events = load_audit_logs(DATA_DIR)
    all_docs = load_sop_documents(KB_PATH, extra_docs=st.session_state.uploaded_docs)

    total_scenarios = len(scenarios)
    resolved_cases = sum(1 for s in scenarios if s.get("case_status") == "Resolved")
    escalation_open_cases = sum(
        1
        for s in scenarios
        if s.get("case_status") != "Resolved"
        and (
            s.get("requires_escalation")
            or s.get("escalation_initiated") == "Yes"
            or s.get("human_handoff_completed") == "Yes"
        )
    )
    pending_cases = sum(
        1
        for s in scenarios
        if s.get("case_status") not in {"Resolved", "Open (Escalation Required)", "Escalated (Pending Review)"}
        and not (
            s.get("requires_escalation")
            or s.get("escalation_initiated") == "Yes"
            or s.get("human_handoff_completed") == "Yes"
        )
    )
    human_reviews = sum(1 for s in scenarios if s.get("human_review_required") == "Yes")
    sop_count = len(all_docs)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="mg-kpi mg-kpi-blue"><div class="mg-kpi-label">Total Scenarios Processed</div>'
            f'<div class="mg-kpi-value">{total_scenarios}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="mg-kpi mg-kpi-green"><div class="mg-kpi-label">Resolved Cases</div>'
            f'<div class="mg-kpi-value">{resolved_cases}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="mg-kpi mg-kpi-amber"><div class="mg-kpi-label">Escalation Required / Unresolved</div>'
            f'<div class="mg-kpi-value">{escalation_open_cases}</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="mg-kpi mg-kpi-purple"><div class="mg-kpi-label">Pending Cases</div>'
            f'<div class="mg-kpi-value">{pending_cases}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        f"SOP Documents Available: **{sop_count}** | "
        f"Human Reviews Required: **{human_reviews}** | "
        f"Workflow Runs Completed: **{total_scenarios}**"
    )

    render_disclaimer_box()

    col_left, col_right = st.columns([1.25, 1])
    with col_left:
        st.subheader("Recent Scenario Activity")
        if scenarios:
            table_rows = []
            for s in reversed(scenarios[-10:]):
                status_val = s.get("case_status", "Pending")
                table_rows.append(
                    {
                        "Scenario ID": s.get("scenario_id", ""),
                        "Category": s.get("category", ""),
                        "Case Status": status_val,
                        "Resolved": "Yes" if status_val == "Resolved" else "No",
                        "Escalation Required": "Yes" if s.get("requires_escalation") else "No",
                        "Escalation Initiated": s.get("escalation_initiated", "Not Recorded"),
                        "Human Handoff Completed": s.get("human_handoff_completed", "Not Recorded"),
                        "Support Person": s.get("assigned_support_person") or "Unassigned",
                        "Human Review": s.get("human_review_completed", "No"),
                        "24h Follow-Up": s.get("followup_24h_status", "Pending"),
                        "7d Follow-Up": s.get("followup_7d_status", "Pending"),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
            render_case_resolution_panel(scenarios, default_scenario_id=scenarios[-1]["scenario_id"], key_prefix="dash")
        else:
            st.info("No scenarios processed yet. Open **Scenario Assessment** from the sidebar to run a fictional scenario.")

        st.subheader("Recent Audit Events")
        df_audit = audit_logs_dataframe(DATA_DIR)
        if not df_audit.empty:
            st.dataframe(df_audit.iloc[::-1].head(10), width="stretch", hide_index=True)
        else:
            st.info("No audit events logged yet. Every agent step is automatically logged once an assessment runs.")

    with col_right:
        st.subheader("Agent Workflow Status")
        last_res = st.session_state.last_result
        if last_res:
            for step in last_res["steps"]:
                st.markdown(
                    f'<div class="mg-card"><strong>{step["agent"]}</strong> &mdash; '
                    f'<code>{step["status"]}</code><br/><span style="color:#5d6488;font-size:0.86rem;">{step["summary"]}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            for name in (
                "1. Intake Agent",
                "2. Safety Triage Agent",
                "3. SOP Retrieval Agent",
                "4. Response Agent",
                "5. Final Review Agent",
            ):
                st.markdown(
                    f'<div class="mg-card"><strong>{name}</strong> &mdash; '
                    f'<code>Ready</code><br/><span style="color:#5d6488;font-size:0.86rem;">Waiting for scenario submission</span></div>',
                    unsafe_allow_html=True,
                )


# ---------------------------------------------------------------------------
# PAGE 2: SCENARIO ASSESSMENT
# ---------------------------------------------------------------------------
elif page == "Scenario Assessment":
    st.subheader("Fictional Scenario Assessment")
    render_disclaimer_box()
    st.caption("Describe a fictional institutional scenario. The workflow will infer its domain and route it automatically.")

    with st.form("scenario_form"):
        description = st.text_area(
            "Scenario Description (required; fictional / synthetic only)",
            height=130,
            placeholder="Describe the incident, setting, affected people, and known facts. Do not include real personal or patient data.",
            key="scenario_desc",
        )
        notes = st.text_input(
            "Optional Notes",
            placeholder="Optional context (e.g., synthetic drill location or role)",
            key="scenario_notes",
        )
        submitted = st.form_submit_button("Run Assessment", type="primary", width="stretch")

    if submitted:
        st.session_state.llm_error = ""
        st.session_state.last_result = None

        try:
            with st.spinner("Running 5-Agent MindGuard AI Workflow..."):
                output = execute_mindguard_workflow(
                    scenario_description=description,
                    category=None,
                    notes=notes,
                    scenario_id=st.session_state.scenario_id,
                    kb_path=KB_PATH,
                    data_dir=DATA_DIR,
                    extra_docs=st.session_state.uploaded_docs,
                    mock_mode=st.session_state.mock_mode,
                )
            st.session_state.last_result = output
            new_sid = output["final"]["scenario_id"]
            st.session_state["assess_select_case"] = new_sid
            st.session_state["dash_select_case"] = new_sid
            st.session_state.scenario_id = generate_scenario_id()
            st.success(f"Assessment completed for {new_sid} and saved to audit log.")
        except LLMServiceError as exc:
            st.session_state.llm_error = str(exc)
        except ValueError as exc:
            st.error(str(exc))

    if st.session_state.llm_error:
        st.error(st.session_state.llm_error)
        if st.button("Switch Back to Mock Mode"):
            st.session_state.mock_mode = True
            st.session_state.llm_error = ""
            st.rerun()

    saved_scenarios = load_scenarios(DATA_DIR)
    if saved_scenarios:
        with st.expander("Load Saved Assessment Result"):
            saved_scenario_ids = [
                str(item["scenario_id"])
                for item in reversed(saved_scenarios)
                if item.get("scenario_id")
            ]
            selected_saved_id = st.selectbox(
                "Saved Scenario ID",
                options=saved_scenario_ids,
                key="assessment_saved_result_id",
            )
            if st.button("Load Saved Assessment", key="load_saved_assessment"):
                saved_result = load_saved_assessment_result(selected_saved_id)
                if not isinstance(saved_result, dict):
                    st.warning(
                        "No saved structured result was found for this case. "
                        "Its available audit metadata remains accessible in Audit Logs."
                    )
                elif ensure_final_json(saved_result, DATA_DIR) is None:
                    st.warning(
                        "Loaded the saved case and audit details. This legacy record does not "
                        "contain saved agent output, so its final JSON and score report cannot "
                        "be reconstructed."
                    )
                    st.session_state.last_result = saved_result
                    st.session_state["assess_select_case"] = selected_saved_id
                    st.session_state["dash_select_case"] = selected_saved_id
                else:
                    st.session_state.last_result = saved_result
                    st.session_state["assess_select_case"] = selected_saved_id
                    st.session_state["dash_select_case"] = selected_saved_id
                    if saved_result.get("evaluation_refreshed"):
                        st.success(
                            f"Loaded {selected_saved_id} and refreshed its stale evaluation "
                            "from the persisted five-agent results."
                        )
                    else:
                        st.success(
                            f"Loaded saved assessment {selected_saved_id} without rerunning the workflow."
                        )
                    st.rerun()

    # Render Assessment Result (All 10 Dynamic Operational Procedure Sections)
    res = st.session_state.last_result
    if isinstance(res, dict) and res:
        if res.get("saved_final_json_only"):
            st.info(
                "The final JSON was recovered from the audit log; detailed agent outputs "
                "were not persisted for this legacy assessment."
            )
        ensure_final_json(res, DATA_DIR)
        if res.get("evaluation_refresh_unavailable"):
            st.error(str(res["evaluation_refresh_unavailable"]))
        final = res.get("final")
        if not isinstance(final, dict):
            final = {}
        response = res.get("response")
        if not isinstance(response, dict):
            response = {}
        proc = final.get("operational_procedure") or {}
        sec1 = proc.get("1_scenario_understanding") or response.get("scenario_understanding", {})
        sec2 = proc.get("2_immediate_action") or response.get("immediate_action", {})
        sec3 = proc.get("3_step_by_step_procedure") or response.get("operational_steps", [])
        sec4 = proc.get("4_escalation_and_communication") or response.get("escalation_and_communication", {})
        sec5 = proc.get("5_sop_references") or {}
        sec6 = proc.get("6_follow_up_procedure") or response.get("follow_up_procedure", [])
        sec7 = proc.get("7_human_review") or {}
        missing_info = sec5.get("missing_information") or final.get("missing_information", [])

        st.divider()
        st.subheader("Dynamic Operational Procedure — Assessment Result")

        if final.get("response_blocked"):
            st.error(
                "Final Review blocked this procedure because its scenario relevance, classification handoff, "
                "or safety checks failed. Do not use it as an operational procedure."
            )

        if final.get("imminent_danger"):
            st.markdown(
                f'<div class="mg-emergency">🚨 {final.get("emergency_instruction", "Immediate qualified human action is required.")}</div>',
                unsafe_allow_html=True,
            )

        mode_label = str(final.get("mode_label") or "Mode not available")
        badge_cls = "mg-badge-sim" if "Mock" in mode_label else "mg-badge-live"
        st.markdown(f'<span class="{badge_cls}">{mode_label}</span>', unsafe_allow_html=True)

        scenario_id = str(final.get("scenario_id") or res.get("scenario_id") or "Not available")
        r1, r2, r3 = st.columns(3)
        r1.metric("Scenario ID", scenario_id)
        r2.metric("Case Status", final.get("case_status", res.get("case_status", "Not available")))
        r3.metric(
            "Human Review Required",
            final.get("human_review_required", res.get("human_review_required", "Not available")),
        )

        st.markdown("#### Agent Execution Steps")
        cols = st.columns(5)
        for col, step in zip(cols, res.get("steps") or []):
            col.markdown(
                f'<div class="mg-card"><strong>{step["agent"]}</strong><br/>'
                f'<code>{step["status"]}</code><br/><span style="font-size:0.82rem;color:#5d6488;">{step["summary"]}</span></div>',
                unsafe_allow_html=True,
            )

        final_json = res.get("final_json")
        if not isinstance(final_json, dict):
            final_json = final.get("final_json")
        required_json_fields = {
            "project",
            "scenario_id",
            "scenario",
            "safety_assessment",
            "sop_retrieval",
            "responsibility",
            "final_review",
            "operational_procedure",
            "parameter_evaluation",
            "score_summary",
            "case_status",
            "human_review_required",
            "final_answer",
        }
        missing_json_fields = (
            sorted(required_json_fields - final_json.keys())
            if isinstance(final_json, dict)
            else []
        )

        # 1. Scenario Summary
        st.markdown("#### 1. Scenario Summary")
        st.info(final.get("operational_summary", "Operational summary is unavailable."))
        su1, su2, su3 = st.columns(3)
        su1.write(f"**Scenario ID:** `{sec1.get('scenario_id', scenario_id)}`")
        su2.write(f"**AI-Detected Scenario Domain:** {sec1.get('auto_domain', sec1.get('scenario_category', final.get('category', 'Not determined')))}")
        su3.write(f"**Primary Setting:** {sec1.get('primary_setting', 'Campus / Institutional Environment')}")
        if sec1.get("classification_uncertain"):
            st.warning(
                "Scenario classification is uncertain. A qualified institutional reviewer must confirm the domain and applicable procedure before action."
            )
        secondary_concerns = sec1.get("secondary_concerns") or []
        if secondary_concerns:
            st.write(f"**Secondary Concerns:** {', '.join(secondary_concerns)}")
        affected_list = sec1.get("affected_people") or []
        roles_list = sec1.get("mentioned_roles") or []
        if affected_list:
            st.write(f"**Affected People:** {', '.join(affected_list)}")
        if roles_list:
            st.write(f"**Relevant Roles Mentioned:** {', '.join(roles_list)}")
        if sec1.get("scenario_summary"):
            st.write(f"**Brief Scenario Summary:** {sec1['scenario_summary']}")

        # 2. Identified Concern
        st.markdown("#### 2. Identified Concern")
        if sec1.get("concern_nature"):
            st.write(f"**Nature of Concern:** {sec1['concern_nature']}")
        for concern in sec1.get("identified_concerns", []):
            st.markdown(f"- {concern}")

        # 3. Immediate Action
        st.markdown("#### 3. Immediate Action")
        ia_left, ia_right = st.columns(2)
        with ia_left:
            st.markdown(
                f'<div class="mg-card">'
                f'<strong>Who Should Respond First:</strong><br/>{sec2.get("first_responder", "Designated Duty Officer")}<br/><br/>'
                f'<strong>What That Person Should Do:</strong><br/>{sec2.get("what_to_do", "")}'
                f'</div>',
                unsafe_allow_html=True,
            )
        with ia_right:
            st.markdown(
                f'<div class="mg-card">'
                f'<strong>What They Should Avoid Doing:</strong><br/>{sec2.get("what_to_avoid", "")}<br/><br/>'
                f'<strong>Immediate Support Required:</strong><br/>{sec2.get("immediate_support_required", "")}'
                f'</div>',
                unsafe_allow_html=True,
            )

        # 4. Detailed Operational Procedure & 5. Responsible Person for Each Step
        st.markdown("#### 4. Detailed Operational Procedure")
        if sec3:
            for step_item in sec3:
                st.markdown(
                    f'<div class="mg-card">'
                    f'<strong>Step {step_item.get("step_number")}: {step_item.get("action")}</strong><br/>'
                    f'<span style="color:#4338ca;"><strong>Responsible Person / Authority:</strong> {step_item.get("responsible_person")}</span><br/>'
                    f'<strong>Detailed Instructions:</strong> {step_item.get("instructions")}<br/>'
                    f'<strong>Who Should Be Informed:</strong> {step_item.get("notify_whom")}<br/>'
                    f'<strong>Expected Outcome:</strong> {step_item.get("expected_outcome")}<br/>'
                    f'<strong>Escalation Condition:</strong> {step_item.get("escalation_condition", "Escalate immediately if acute safety risk emerges.")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("#### 5. Responsible Person for Each Step")
            resp_rows = [
                {
                    "Step #": s.get("step_number"),
                    "Responsible Person / Authority": s.get("responsible_person", ""),
                    "Action to Perform": s.get("action", ""),
                    "Whom to Inform": s.get("notify_whom", ""),
                    "Expected Outcome": s.get("expected_outcome", ""),
                    "Escalation Condition": s.get("escalation_condition", ""),
                }
                for s in sec3
            ]
            st.dataframe(pd.DataFrame(resp_rows), width="stretch", hide_index=True)

        # 6. Communication and Escalation
        st.markdown("#### 6. Communication and Escalation")
        st.write(f"**When Escalation Is Necessary:** {sec4.get('escalation_necessary', final.get('routing_status', 'Human review required'))}")
        whom_list = sec4.get("whom_to_inform", [])
        if whom_list:
            st.write("**Whom to Inform & When:**")
            for target in whom_list:
                st.markdown(f"- {target}")
        if sec4.get("why_notification_required"):
            st.write(f"**Why Notification Is Required:** {sec4['why_notification_required']}")
        if sec4.get("emergency_action"):
            st.warning(f"**Emergency Action:** {sec4['emergency_action']}")

        # 7. SOP References & Missing Information
        st.markdown("#### 7. SOP References (TF-IDF + Keyword Retrieval)")
        retrieved_sections = final.get("retrieved_sections") or []
        if retrieved_sections:
            for ref in retrieved_sections:
                with st.expander(f"[{ref['doc_id']}] {ref['title']} (Score: {ref['score']})"):
                    st.write(f"**Issuing Organization:** {ref['issuing_organization']}")
                    st.write(f"**Publication Date:** {ref['publication_date']}")
                    st.write(f"**Section / Page / Paragraph:** {ref['section_reference']}")
                    st.write(f"**Verification Status:** {ref['verification_status']}")
                    st.write(f"**URL:** {ref['url']}")
                    st.write(f"**Retrieved Text:** {ref['retrieved_text']}")
        else:
            st.warning("No SOP passages matched above threshold.")

        if missing_info:
            st.markdown("**Clearly Identified Missing Information (Not Covered by Retrieved SOPs):**")
            for gap in missing_info:
                st.markdown(f"- {gap}")

        # 8. Follow-up Actions
        st.markdown("#### 8. Follow-up Actions")
        if sec6:
            for idx, f_item in enumerate(sec6, start=1):
                st.markdown(f"{idx}. {f_item}")

        # 9. Human Review Status & Completeness Validation
        st.markdown("#### 9. Human Review Status & Validation")
        scenarios_now = load_scenarios(DATA_DIR)
        current_rec = next((s for s in scenarios_now if s.get("scenario_id") == scenario_id), {})
        live_case_status = current_rec.get("case_status", final.get("case_status", "Not available"))
        live_escalation_required = bool(
            current_rec.get("requires_escalation", final.get("requires_escalation"))
            or current_rec.get("imminent_danger", final.get("imminent_danger"))
        )

        st.write(
            f"**Human Review Required:** {sec7.get('human_review_required', final.get('human_review_required', 'Not available'))} | "
            f"**Current Case Status:** {live_case_status} | "
            f"**Procedure Complete:** {'Blocked' if final.get('response_blocked') else ('Yes' if final.get('completeness_passed', False) else 'Incomplete Sections Flagged')} | "
            f"**SOP Grounding:** {'Validated' if final.get('grounding_validated', False) else 'Not Validated – No relevant approved institutional SOP found.'}"
        )
        st.write(
            f"**Escalation Required:** {'Yes' if live_escalation_required else 'No'} | "
            f"**Escalation Initiated:** {current_rec.get('escalation_initiated', 'Not Recorded')} | "
            f"**Human Handoff Completed:** {current_rec.get('human_handoff_completed', 'Not Recorded')}"
        )
        st.write(f"**Reason for Human Review:** {final.get('reason_for_human_review', 'Qualified human review is required.')}")
        if sec7.get("guidance"):
            st.write(f"**When Qualified Professional / Institutional Takeover Is Required:** {sec7['guidance']}")
        if final.get("missing_sections"):
            st.error(f"Missing procedure sections detected: {', '.join(final['missing_sections'])}")
        if final.get("warnings"):
            for warn in final["warnings"]:
                st.warning(warn)

        # 10. Safety Disclaimer & PDF Report Export
        st.markdown("#### 10. Safety Disclaimer")
        st.warning(final.get("disclaimer", "Decision-support output requires qualified human review."))

        pdf_bytes = generate_assessment_pdf(res, case_record=current_rec)
        st.download_button(
            "Download Assessment Report (PDF)",
            data=pdf_bytes,
            file_name=f"{scenario_id}_assessment_report.pdf",
            mime="application/pdf",
            width="stretch",
        )

        if not isinstance(final_json, dict):
            st.warning(
                "This saved assessment has no recoverable structured JSON or score report. "
                "Its available case and audit metadata remain accessible; legacy records "
                "may predate structured-result persistence."
            )
        else:
            if missing_json_fields:
                st.warning(
                    "This saved structured response is incomplete (missing: "
                    + ", ".join(missing_json_fields)
                    + "). Re-run the scenario to generate a complete response."
                )

            st.markdown("#### OPERATIONAL PROCEDURE OVERALL EVALUATION")
            st.write(f"**Scenario ID:** {final_json.get('scenario_id', 'Not recorded')}")
            st.write(
                "**Scenario:** "
                f"{(final_json.get('scenario') or {}).get('domain', 'Not determined')} — "
                f"{(final_json.get('scenario') or {}).get('incident_type', 'Not determined')}"
            )
            st.write(
                "**Scenario description:** "
                f"{(final_json.get('scenario') or {}).get('description', 'Not recorded')}"
            )
            scenario_info = final_json.get("scenario") or {}
            st.markdown("**Scenario Classification (separate from AI performance score)**")
            classification_cols = st.columns(2)
            classification_cols[0].write(
                f"**Domain:** {scenario_info.get('domain', 'Not determined')}"
            )
            classification_cols[1].write(
                f"**Incident type:** {scenario_info.get('incident_type', 'Not determined')}"
            )
            st.markdown("**Generated Operational Procedure**")
            for procedure_step in final_json.get("operational_procedure") or []:
                st.markdown(
                    f"{procedure_step.get('step_number', procedure_step.get('step'))}. "
                    f"**{procedure_step.get('action', 'No action specified')}** — "
                    f"{procedure_step.get('instructions', 'No instructions specified')}"
                )
            expected_criteria = final_json.get("expected_evaluation_criteria") or {}
            expected_actions = expected_criteria.get("scenario_specific_response_elements") or []
            st.markdown("**Independently Expected Actions**")
            if expected_actions:
                for action in expected_actions:
                    st.markdown(f"- {action}")
            else:
                st.info("No independent scenario-specific action criteria are stored for this result.")

            action_comparison = final_json.get("action_comparison") or []
            st.markdown("**Expected vs. Generated Action Comparison**")
            if action_comparison:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Expected Action": item.get("expected_action", ""),
                                "AI Generated Action": item.get("actual_action", ""),
                                "Result": item.get("status", "NOT EVALUATED"),
                                "Reason": item.get("reason", ""),
                                "Evidence": item.get("supporting_evidence", ""),
                            }
                            for item in action_comparison
                        ]
                    ),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No action comparison was persisted for this assessment.")
            missing_actions = final_json.get("missing_actions") or []
            st.markdown("**Missing or Incorrect Actions**")
            if missing_actions:
                for action in missing_actions:
                    st.error(str(action))
            else:
                st.write("No missing expected actions were detected.")
            incorrect_actions = final_json.get("incorrect_actions") or []
            if incorrect_actions:
                st.markdown("**Incorrect Actions**")
                for action in incorrect_actions:
                    st.error(
                        f"{action.get('expected_action', 'Expected action')}: "
                        f"{action.get('actual_action', 'No generated action')}"
                    )
            unsafe_actions = final_json.get("unsafe_actions") or []
            if unsafe_actions:
                st.markdown("**Unsafe Generated Actions**")
                for action in unsafe_actions:
                    st.error(str(action))
            st.markdown("**Correct and Partially Correct Actions**")
            correct_actions = final_json.get("correct_actions") or []
            partially_correct_actions = final_json.get("partially_correct_actions") or []
            if correct_actions or partially_correct_actions:
                for action in correct_actions:
                    st.success(str(action.get("expected_action", action)))
                for action in partially_correct_actions:
                    st.warning(str(action.get("expected_action", action)))
            else:
                st.write("No generated action was classified as correct or partially correct.")
            st.markdown("**Parameter-Based Score Report**")
            st.caption(
                "The scenario classification describes incident risk; the score below measures "
                "the generated response against its independent evaluation criteria."
            )
            score_summary = final_json.get("score_summary")
            parameter_evaluation = final_json.get("parameter_evaluation")
            if isinstance(score_summary, dict) and isinstance(parameter_evaluation, list):
                percentage = score_summary.get("percentage")
                total_marks = int(
                    score_summary.get("total_marks", score_summary.get("maximum_marks", 100))
                    or 100
                )
                available_marks = int(score_summary.get("available_marks", 0) or 0)
                evaluated_rows = [
                    item
                    for item in parameter_evaluation
                    if isinstance(item, dict)
                    and item.get("status") not in {"NOT EVALUATED", "NOT VALIDATED"}
                    and isinstance(item.get("obtained_marks"), (int, float))
                ]
                complete_evaluation = (
                    score_summary.get("evaluation_status") == "COMPLETE"
                    and
                    len(evaluated_rows) == 8
                    and sum(int(item.get("maximum_marks", 0) or 0) for item in evaluated_rows)
                    == total_marks
                    and available_marks == total_marks
                    and isinstance(percentage, (int, float))
                )
                percentage_display = (
                    f"{float(percentage):.1f}%"
                    if complete_evaluation
                    else "Not available"
                )
                percentage_basis = score_summary.get("percentage_basis") or (
                    f"{score_summary.get('obtained_marks', 0)}/"
                    f"{available_marks} evaluated marks "
                    f"({available_marks}/{total_marks} maximum marks evaluated)"
                    if available_marks
                    else "No independently evaluated marks"
                )
                score_cols = st.columns(4)
                score_cols[0].metric(
                    "Evaluated Parameters",
                    f"{len(evaluated_rows)}/8",
                )
                score_cols[1].metric(
                    "Obtained / Available",
                    f"{score_summary.get('obtained_marks', 'Not evaluated')} / "
                    f"{score_summary.get('available_marks', 'Not evaluated')}",
                )
                score_cols[2].metric("Overall Percentage", percentage_display)
                overall_status = (
                    score_summary.get(
                        "overall_status",
                        score_summary.get("final_result", "NOT EVALUATED"),
                    )
                    if complete_evaluation
                    else "PROVISIONAL – EVALUATION INCOMPLETE"
                )
                score_cols[3].metric("Overall Status", overall_status)
                st.caption(
                    f"{percentage_basis} Maximum score, when complete: {total_marks} marks."
                )

                if not complete_evaluation:
                    st.warning(
                        f"Provisional evaluation: {len(evaluated_rows)}/8 parameters evaluated; "
                        f"{score_summary.get('obtained_marks', 0)}/{available_marks} available marks. "
                        "No overall score out of 100 or overall percentage is assigned."
                    )
                if score_summary.get("critical_failures"):
                    st.error("Critical safety, escalation, or grounding failures require human review.")
                for failure in score_summary.get("critical_failures") or []:
                    st.error(f"🚨 {failure}")

                if all(isinstance(item, dict) for item in parameter_evaluation):
                    score_rows = [
                        {
                            "Parameter": item.get("parameter", "Not available"),
                            "Maximum Marks": item.get("maximum_marks", "Not available"),
                            "Obtained Marks": (
                                f"{item.get('obtained_marks'):g}"
                                if isinstance(item.get("obtained_marks"), (int, float))
                                else "Not evaluated"
                            ),
                            "Status": item.get("status", "NOT EVALUATED"),
                            "Explanation": item.get("explanation", ""),
                            "Supporting Evidence": item.get(
                                "supporting_evidence",
                                f"Expected: {item.get('expected_result', 'Not provided')}; "
                                f"Observed: {item.get('actual_result', 'Not provided')}",
                            ),
                            "Improvement Required": item.get(
                                "improvement_required", ""
                            ),
                        }
                        for item in parameter_evaluation
                    ]
                    st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)

                failed_parameters = score_summary.get("failed_parameters") or []
                st.write(
                    "**Failed Parameters:** "
                    + (", ".join(str(item) for item in failed_parameters) or "None")
                )
                missing_evidence = score_summary.get("missing_evidence") or []
                if missing_evidence:
                    st.markdown("**Missing Evidence:**")
                    for item in missing_evidence:
                        if isinstance(item, dict):
                            st.markdown(
                                f"- **{item.get('parameter', 'Parameter')}:** "
                                f"{item.get('reason', 'Evidence was not available.')}"
                            )
                        else:
                            st.markdown(f"- {item}")
                else:
                    st.write("**Missing Evidence:** None")

                recommendations = (
                    score_summary.get("improvement_recommendations")
                    or (final_json.get("final_answer") or {}).get("recommendations")
                    or []
                )
                if recommendations:
                    st.markdown("**Improvement Recommendations:**")
                    for recommendation in recommendations:
                        st.markdown(f"- {recommendation}")
                else:
                    st.write("**Improvement Recommendations:** None")
            else:
                st.warning("Parameter scores are unavailable in this saved response.")

            try:
                final_json_bytes = json.dumps(
                    final_json, ensure_ascii=False, indent=2
                ).encode("utf-8")
            except (TypeError, ValueError) as exc:
                st.warning(f"The structured response is not JSON-serializable: {exc}")
            else:
                st.markdown("#### Final Structured JSON Response")
                st.download_button(
                    "Download Final JSON Response",
                    data=final_json_bytes,
                    file_name=f"{scenario_id}_final_response.json",
                    mime="application/json",
                    width="stretch",
                )
                st.json(final_json)

        render_case_resolution_panel(scenarios_now, default_scenario_id=scenario_id, key_prefix="assess")
    elif res is not None:
        st.warning("The saved assessment result has an unsupported structure.")


# ---------------------------------------------------------------------------
# PAGE 3: AI AGENT WORKFLOW
# ---------------------------------------------------------------------------
elif page == "AI Agent Workflow":
    st.subheader("5-Agent Decision-Support Architecture")
    render_disclaimer_box()

    agents_info = [
        ("Agent 1: Intake Agent", "Validates minimum text length, blocks real personal/patient data, generates Scenario ID, and normalizes input."),
        ("Agent 2: Safety Triage Agent", "Applies conservative routing, detects explicit self-harm/danger indicators, never diagnoses or scores clinically, and never declares a person 'safe'."),
        ("Agent 3: SOP Retrieval Agent", "Queries the sample SOP JSON + uploaded docs using TF-IDF & keyword scoring without inventing policies or URLs."),
        ("Agent 4: Response Agent", "Synthesizes an operational summary (Mock Mode or optional Groq LLM), separating retrieved source facts from generated suggestions."),
        ("Agent 5: Final Review Agent", "Verifies required output fields, enforces mandatory human-review flags, and attaches emergency & disclaimer notices."),
    ]
    last_steps = {s["agent"].split(". ", 1)[1]: s for s in st.session_state.last_result["steps"]} if st.session_state.last_result else {}

    for title, desc in agents_info:
        short_name = title.split(": ", 1)[1]
        live = last_steps.get(short_name)
        status_txt = f"{live['status']} — {live['summary']}" if live else "Ready (No run executed yet in this session)"
        st.markdown(
            f'<div class="mg-card"><strong>{title}</strong><br/>'
            f'<span style="color:#4b5275;">{desc}</span><br/>'
            f'<span style="font-size:0.84rem;color:#4338ca;"><strong>Latest Status:</strong> {status_txt}</span></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 4: SOP KNOWLEDGE BASE
# ---------------------------------------------------------------------------
elif page == "SOP Knowledge Base":
    st.subheader("SOP Knowledge Base & Document Retrieval")
    st.info(
        "Fictional sample SOP entries are clearly labeled as demonstration content and are NOT official law, "
        "clinical guidance, or company policy. Verified public references include exact issuing metadata and URLs."
    )

    uploaded_file = st.file_uploader("Upload Sample SOP Document (.txt or .pdf)", type=["txt", "pdf"])
    if uploaded_file is not None:
        try:
            parsed_doc = parse_uploaded_document(uploaded_file.name, uploaded_file.getvalue())
            existing_titles = {d["title"] for d in st.session_state.uploaded_docs}
            if parsed_doc["title"] not in existing_titles:
                st.session_state.uploaded_docs.append(parsed_doc)
                st.success(f"Added '{uploaded_file.name}' as {parsed_doc['verification_status']}.")
        except ValueError as exc:
            st.error(str(exc))

    all_docs = load_sop_documents(KB_PATH, extra_docs=st.session_state.uploaded_docs)

    query = st.text_input("Search SOP Content (TF-IDF + Keyword Retrieval)", placeholder="e.g., emergency escalation, Tele-MANAS, hostel ragging, privacy")
    if query.strip():
        results = search_sop_documents(query, all_docs, top_k=5, min_score=0.02)
        st.markdown(f"**Search Results ({len(results)} matched):**")
        for doc in results:
            with st.expander(f"[{doc['doc_id']}] {doc['title']} (Relevance: {doc['score']})"):
                st.write(f"**Verification:** {doc['verification_status']}")
                st.write(f"**Issuing Organization:** {doc['issuing_organization']} | **Date:** {doc['publication_date']}")
                st.write(f"**Section:** {doc['section_reference']}")
                st.write(f"**URL:** {doc['url']}")
                st.write(doc["text"])

    st.markdown("#### All Available SOP Documents")
    for doc in all_docs:
        with st.expander(f"[{doc['doc_id']}] {doc['title']} — ({doc['verification_status']})"):
            st.write(f"**Category:** {doc['category']}")
            st.write(f"**Issuing Organization:** {doc['issuing_organization']}")
            st.write(f"**Publication Date:** {doc['publication_date']}")
            st.write(f"**Exact Section/Page/Paragraph:** {doc['section_reference']}")
            st.write(f"**URL:** {doc['url']}")
            st.write(f"**Text:** {doc['text']}")

    if st.session_state.last_result:
        st.markdown("#### Passages Retrieved in Latest Assessment")
        for ref in st.session_state.last_result["final"]["retrieved_sections"]:
            st.markdown(f"- **[{ref['doc_id']}] {ref['title']}** ({ref['section_reference']}): {ref['retrieved_text']}")


# ---------------------------------------------------------------------------
# PAGE 5: AUDIT LOGS
# ---------------------------------------------------------------------------
elif page == "Audit Logs":
    st.subheader("Structured Workflow JSON Audit Logs & Case Tracking")
    st.caption(
        "Complete JSON audit trail (`data/audit_logs.json` + Python `logging`) and case lifecycle tracker. "
        "Zero real student/patient PII or API secrets are stored; existing historical audit records are preserved."
    )

    df_cases = scenarios_dataframe(DATA_DIR)
    df = audit_logs_dataframe(DATA_DIR)
    raw_events = load_audit_logs(DATA_DIR)

    if df.empty and df_cases.empty:
        st.info("No audit logs recorded yet. Run an assessment on the **Scenario Assessment** page.")
    else:
        st.markdown("#### Filter Case History & Audit Records")
        c1, c2, c3, c4, c5 = st.columns(5)
        all_sids = sorted({x for x in list(df_cases.get("Scenario ID", [])) + list(df.get("Scenario ID", [])) if x})
        all_cats = sorted({x for x in list(df_cases.get("Category", [])) + list(df.get("Scenario Category", [])) if x})

        scen_filter = c1.multiselect("Scenario ID", options=all_sids, key="audit_sid_filter")
        cat_filter = c2.multiselect("Category", options=all_cats, key="audit_cat_filter")
        pending_filter = c3.selectbox(
            "Pending / Lifecycle Status",
            options=["All Cases", "Pending Only", "Escalated / Open Only", "Completed Cases (Resolved)"],
            key="audit_lifecycle_filter",
        )
        esc_filter = c4.selectbox(
            "Escalation Status",
            options=["All", "Escalation Required / In Progress Only", "No Escalation Required"],
            key="audit_esc_filter",
        )
        completed_only = c5.checkbox("Show Completed Cases Only", value=False, key="audit_completed_only")

        if not df_cases.empty:
            cases_filtered = df_cases.copy()
            if scen_filter:
                cases_filtered = cases_filtered[cases_filtered["Scenario ID"].isin(scen_filter)]
            if cat_filter:
                cases_filtered = cases_filtered[cases_filtered["Category"].isin(cat_filter)]
            if pending_filter == "Pending Only":
                cases_filtered = cases_filtered[cases_filtered["Case Status"].str.contains("Pending", case=False, na=False)]
            elif pending_filter == "Escalated / Open Only":
                cases_filtered = cases_filtered[cases_filtered["Case Status"].str.contains("Escalation|Escalated", case=False, na=False)]
            elif pending_filter == "Completed Cases (Resolved)":
                cases_filtered = cases_filtered[cases_filtered["Completed"] == "Yes"]
            if esc_filter == "Escalation Required / In Progress Only":
                cases_filtered = cases_filtered[cases_filtered["Escalation Required"] == "Yes"]
            elif esc_filter == "No Escalation Required":
                cases_filtered = cases_filtered[cases_filtered["Escalation Required"] == "No"]
            if completed_only:
                cases_filtered = cases_filtered[cases_filtered["Completed"] == "Yes"]

            st.markdown(f"**Case Lifecycle & Follow-Up Tracker ({len(cases_filtered)} matching scenario(s))**")
            st.dataframe(cases_filtered.iloc[::-1], width="stretch", hide_index=True)

        if not df.empty:
            st.markdown("#### Detailed Agent Workflow JSON Audit Events")
            f1, f2, f3 = st.columns(3)
            event_filter = f1.multiselect("Filter by Event Name", options=sorted(x for x in df["Event Name"].unique() if x))
            agent_filter = f2.multiselect("Filter by Agent", options=sorted(x for x in df["Agent Name"].unique() if x))
            status_filter = f3.multiselect("Filter by Execution Status", options=sorted(x for x in df["Execution Status"].unique() if x))

            filtered = df.copy()
            if scen_filter:
                filtered = filtered[filtered["Scenario ID"].isin(scen_filter)]
            if cat_filter:
                filtered = filtered[filtered["Scenario Category"].isin(cat_filter)]
            if not df_cases.empty and (pending_filter != "All Cases" or completed_only):
                matching_case_sids = set(cases_filtered["Scenario ID"].tolist())
                filtered = filtered[filtered["Scenario ID"].isin(matching_case_sids)]
            if esc_filter == "Escalation Required / In Progress Only":
                filtered = filtered[filtered["Escalation Required"] == True]  # noqa: E712
            elif esc_filter == "No Escalation Required":
                filtered = filtered[filtered["Escalation Required"] == False]  # noqa: E712
            if event_filter:
                filtered = filtered[filtered["Event Name"].isin(event_filter)]
            if agent_filter:
                filtered = filtered[filtered["Agent Name"].isin(agent_filter)]
            if status_filter:
                filtered = filtered[filtered["Execution Status"].isin(status_filter)]

            st.dataframe(filtered.iloc[::-1], width="stretch", hide_index=True)

            st.markdown("#### Inspect Complete JSON Audit Records by Scenario ID")
            scen_ids = list(dict.fromkeys(reversed([e.get("scenario_id", "") for e in raw_events if e.get("scenario_id")])))
            if scen_ids:
                chosen_sid = st.selectbox("Select Scenario ID to Inspect Raw JSON Events", options=scen_ids, key="audit_json_sid")
                scen_events = [e for e in raw_events if e.get("scenario_id") == chosen_sid]
                st.json(scen_events)

            d1, d2 = st.columns(2)
            d1.download_button(
                "Download Filtered Audit Log (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="mindguard_audit_logs.csv",
                mime="text/csv",
                width="stretch",
            )
            d2.download_button(
                "Download Complete Audit Log (JSON)",
                data=json.dumps(raw_events, indent=2).encode("utf-8"),
                file_name="mindguard_audit_logs.json",
                mime="application/json",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# PAGE 6: PROJECT INFORMATION
# ---------------------------------------------------------------------------
elif page == "Project Information":
    st.subheader("Project Information & Architecture")
    st.markdown(
        """
        **Project:** MindGuard AI &mdash; Mental Wellness Crisis Response SOP Pipeline  
        **Context:** Applied AI / Python Engineering Internship Assessment (Johan Brown Publishing Private Limited)  

        #### Core Design Decisions
        - **Mock Mode by Default:** Reviewers can evaluate the complete 5-agent workflow offline without API keys. Optional Groq Llama inference reads `GROQ_API_KEY` from `.env` or Streamlit secrets.
        - **Conservative Safety Routing:** Automated keyword checks cannot prove someone is safe. Therefore, the Safety Triage Agent never diagnoses, never outputs a clinical risk score, and never labels scenarios as "low risk" or "safe".
        - **Grounding Integrity:** SOP retrieval uses scikit-learn TF-IDF + keyword overlap over clearly labeled fictional demonstration SOPs and verified public references—preventing fabricated policies or URLs.
        - **Structured Auditability:** Every agent transition writes to both Python `logging` (`data/mindguard_audit.log`) and `data/audit_logs.json`.
        """
    )
    render_disclaimer_box()
