"""MindGuard AI — Mental Wellness Crisis Response SOP Pipeline (Streamlit Dashboard)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from agents.intake_agent import generate_scenario_id
from services.audit_service import (
    audit_logs_dataframe,
    load_audit_logs,
    load_scenarios,
    update_case_resolution,
)
from services.llm_service import LLMServiceError, resolve_groq_api_key
from services.retrieval_service import load_sop_documents, parse_uploaded_document, search_sop_documents
from services.workflow_service import execute_mindguard_workflow

APP_DIR = Path(__file__).resolve().parent
KB_PATH = APP_DIR / "knowledge_base" / "sample_sop.json"
DATA_DIR = APP_DIR / "data"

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
if "scenario_category" not in st.session_state:
    st.session_state.scenario_category = "Emotional Distress"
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
    """Render backend-validated human review & case resolution controls."""
    if not scenarios:
        return

    st.subheader("Human Review & Case Resolution")
    id_options = [s["scenario_id"] for s in reversed(scenarios)]
    default_idx = id_options.index(default_scenario_id) if default_scenario_id in id_options else 0
    selected_id = st.selectbox(
        "Select Case to Review / Resolve",
        options=id_options,
        index=default_idx,
        key=f"{key_prefix}_select_case",
    )
    record = next(s for s in scenarios if s["scenario_id"] == selected_id)

    st.caption(
        f"Current Backend Status: **{record.get('case_status', 'Pending')}** | "
        f"Requires Escalation: **{'Yes' if record.get('requires_escalation') else 'No'}**"
    )

    with st.form(f"{key_prefix}_resolution_form"):
        c1, c2 = st.columns(2)
        assigned_person = c1.text_input(
            "Assigned Support Person *",
            value=record.get("assigned_support_person", ""),
            placeholder="e.g., Dr. Meera Nair (Duty Counsellor)",
        )
        escalated = c2.selectbox(
            "Escalated *",
            options=["No", "Yes"],
            index=1 if record.get("escalated") == "Yes" else 0,
        )
        c3, c4 = st.columns(2)
        human_review_done = c3.selectbox(
            "Qualified Human Review Completed *",
            options=["No", "Yes"],
            index=1 if record.get("human_review_completed") == "Yes" else 0,
        )
        requested_status = c4.selectbox(
            "Target Case Status",
            options=["Keep Open / Pending", "Resolved"],
            index=1 if record.get("case_status") == "Resolved" else 0,
        )
        escalation_details = st.text_area(
            "Escalation / Resolution Documentation *",
            value=record.get("escalation_details", ""),
            placeholder="Document exact escalation actions, responder handoff, or qualified review notes (required for closure).",
        )
        save_btn = st.form_submit_button("Validate & Update Case Status", type="primary")

    if save_btn:
        target = "Resolved" if requested_status == "Resolved" else "Pending"
        mode_str = "Mock" if st.session_state.mock_mode else "LLM"
        outcome = update_case_resolution(
            DATA_DIR,
            scenario_id=selected_id,
            escalated=escalated,
            escalation_details=escalation_details,
            assigned_support_person=assigned_person,
            human_review_completed=human_review_done,
            requested_status=target,
            mode=mode_str,
        )
        validation = outcome["validation"]
        updated_record = outcome["record"]
        if target == "Resolved" and not validation["valid_for_closure"]:
            bullet_list = "\n".join(f"- {msg}" for msg in validation["validation_errors"])
            st.error(
                f"Cannot mark **{selected_id}** as **Resolved**. "
                f"Backend status remains **{updated_record['case_status']}**.\n\n"
                f"**Missing / incomplete requirements:**\n{bullet_list}"
            )
        else:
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
    escalated_open_cases = sum(
        1
        for s in scenarios
        if s.get("case_status") != "Resolved"
        and (s.get("escalated") == "Yes" or s.get("requires_escalation") or "Escalation" in str(s.get("case_status", "")))
    )
    pending_cases = sum(
        1
        for s in scenarios
        if s.get("case_status") not in {"Resolved", "Open (Escalation Required)", "Escalated (Pending Review)"}
        and not (s.get("escalated") == "Yes" or s.get("requires_escalation"))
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
            f'<div class="mg-kpi mg-kpi-amber"><div class="mg-kpi-label">Escalated / Urgent (Unresolved)</div>'
            f'<div class="mg-kpi-value">{escalated_open_cases}</div></div>',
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
                        "Escalated": s.get("escalated", "No"),
                        "Support Person": s.get("assigned_support_person") or "Unassigned",
                        "Human Review": s.get("human_review_completed", "No"),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
            render_case_resolution_panel(scenarios, key_prefix="dash")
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

    # Sample synthetic loaders
    st.markdown("**Load a Synthetic Sample Scenario (Optional):**")
    s1, s2, s3, s4 = st.columns(4)
    if s1.button("Sample 1: Academic Distress", width="stretch"):
        st.session_state.scenario_id = generate_scenario_id()
        st.session_state.scenario_category = "Emotional Distress"
        st.session_state.scenario_desc = (
            "A fictional engineering student reports feeling overwhelmed with exams, "
            "has trouble sleeping for several nights, and says they feel like giving up."
        )
        st.session_state.scenario_notes = "Synthetic classroom gatekeeper observation."
    if s2.button("Sample 2: Self-Harm Intent", width="stretch"):
        st.session_state.scenario_id = generate_scenario_id()
        st.session_state.scenario_category = "Emergency Escalation"
        st.session_state.scenario_desc = (
            "A fictional hostel resident locked their room door and sent a message expressing "
            "suicidal intent and thoughts of self-harm."
        )
        st.session_state.scenario_notes = "Synthetic night-warden drill scenario."
    if s3.button("Sample 3: Hostel Harassment", width="stretch"):
        st.session_state.scenario_id = generate_scenario_id()
        st.session_state.scenario_category = "Hostel / Peer Safety"
        st.session_state.scenario_desc = (
            "A fictional first-year student reports severe hostel ragging and bullying by seniors "
            "and appears visibly panicked."
        )
        st.session_state.scenario_notes = "Synthetic residential safety drill."
    if s4.button("New Scenario ID", width="stretch"):
        st.session_state.scenario_id = generate_scenario_id()

    with st.form("scenario_form"):
        col_a, col_b = st.columns([1, 1])
        with col_a:
            scen_id = st.text_input("Scenario ID (Auto-Generated)", value=st.session_state.scenario_id, disabled=True)
        with col_b:
            category = st.selectbox(
                "Scenario Category",
                ["Emotional Distress", "Emergency Escalation", "Hostel / Peer Safety", "Academic & Preventive", "General Support"],
                index=["Emotional Distress", "Emergency Escalation", "Hostel / Peer Safety", "Academic & Preventive", "General Support"].index(
                    st.session_state.scenario_category
                )
                if st.session_state.scenario_category
                in ["Emotional Distress", "Emergency Escalation", "Hostel / Peer Safety", "Academic & Preventive", "General Support"]
                else 0,
            )

        description = st.text_area(
            "Scenario Description (Fictional / Synthetic Scenarios Only)",
            value=st.session_state.scenario_desc,
            height=130,
            placeholder="Describe a fictional student/campus mental wellness scenario. Do NOT include real names, emails, phone numbers, or patient data.",
        )
        notes = st.text_input(
            "Optional Notes",
            value=st.session_state.scenario_notes,
            placeholder="Optional context (e.g., synthetic drill location or role)",
        )
        submitted = st.form_submit_button("Run Assessment", type="primary", width="stretch")

    if submitted:
        st.session_state.scenario_desc = description
        st.session_state.scenario_category = category
        st.session_state.scenario_notes = notes
        st.session_state.llm_error = ""

        try:
            with st.spinner("Running 5-Agent MindGuard AI Workflow..."):
                output = execute_mindguard_workflow(
                    scenario_description=description,
                    category=category,
                    notes=notes,
                    scenario_id=st.session_state.scenario_id,
                    kb_path=KB_PATH,
                    data_dir=DATA_DIR,
                    extra_docs=st.session_state.uploaded_docs,
                    mock_mode=st.session_state.mock_mode,
                )
            st.session_state.last_result = output
            st.session_state.scenario_id = generate_scenario_id()
            st.success(f"Assessment completed for {output['final']['scenario_id']} and saved to audit log.")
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

    # Render Assessment Result
    res = st.session_state.last_result
    if res:
        final = res["final"]
        st.divider()
        st.subheader("Assessment Result")

        if final["imminent_danger"]:
            st.markdown(f'<div class="mg-emergency">🚨 {final["emergency_instruction"]}</div>', unsafe_allow_html=True)

        badge_cls = "mg-badge-sim" if "Mock" in final["mode_label"] else "mg-badge-live"
        st.markdown(f'<span class="{badge_cls}">{final["mode_label"]}</span>', unsafe_allow_html=True)

        r1, r2, r3 = st.columns(3)
        r1.metric("Scenario ID", final["scenario_id"])
        r2.metric("Case Status", final["case_status"])
        r3.metric("Human Review Required", final["human_review_required"])

        st.markdown("#### Agent Execution Steps")
        cols = st.columns(5)
        for col, step in zip(cols, res["steps"]):
            col.markdown(
                f'<div class="mg-card"><strong>{step["agent"]}</strong><br/>'
                f'<code>{step["status"]}</code><br/><span style="font-size:0.82rem;color:#5d6488;">{step["summary"]}</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown(f"**Reason for Human Review:** {final['reason_for_human_review']}")
        st.markdown("#### Operational Summary")
        st.info(final["operational_summary"])

        col_src, col_gen = st.columns(2)
        with col_src:
            st.markdown("#### Source-Supported Information (Retrieved from KB)")
            if final["source_supported_information"]:
                for item in final["source_supported_information"]:
                    st.markdown(f"- {item}")
            else:
                st.caption("No matching SOP passages retrieved.")

        with col_gen:
            st.markdown("#### Recommended Next Operational Steps (Generated)")
            for step_txt in final["recommended_next_steps"]:
                st.markdown(f"- {step_txt}")

        st.markdown("#### Retrieved SOP Sections & Source References")
        if final["retrieved_sections"]:
            for ref in final["retrieved_sections"]:
                with st.expander(f"[{ref['doc_id']}] {ref['title']} (Score: {ref['score']})"):
                    st.write(f"**Issuing Organization:** {ref['issuing_organization']}")
                    st.write(f"**Publication Date:** {ref['publication_date']}")
                    st.write(f"**Section / Page / Paragraph:** {ref['section_reference']}")
                    st.write(f"**Verification Status:** {ref['verification_status']}")
                    st.write(f"**URL:** {ref['url']}")
                    st.write(f"**Retrieved Text:** {ref['retrieved_text']}")
        else:
            st.warning("No SOP passages matched above threshold.")

        st.warning(final["disclaimer"])
        scenarios_now = load_scenarios(DATA_DIR)
        render_case_resolution_panel(scenarios_now, default_scenario_id=final["scenario_id"], key_prefix="assess")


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
    st.subheader("Workflow Audit Logs")
    st.caption("Structured local audit log (`data/audit_logs.json` + Python `logging`). Zero real student or patient PII is stored.")

    df = audit_logs_dataframe(DATA_DIR)
    if df.empty:
        st.info("No audit logs recorded yet. Run an assessment on the **Scenario Assessment** page.")
    else:
        f1, f2, f3 = st.columns(3)
        agent_filter = f1.multiselect("Filter by Agent", options=sorted(df["Agent Name"].unique()))
        status_filter = f2.multiselect("Filter by Status", options=sorted(df["Execution Status"].unique()))
        mode_filter = f3.multiselect("Filter by Mode", options=sorted(df["Mode"].unique()))

        filtered = df.copy()
        if agent_filter:
            filtered = filtered[filtered["Agent Name"].isin(agent_filter)]
        if status_filter:
            filtered = filtered[filtered["Execution Status"].isin(status_filter)]
        if mode_filter:
            filtered = filtered[filtered["Mode"].isin(mode_filter)]

        st.dataframe(filtered.iloc[::-1], width="stretch", hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "Download Audit Log (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="mindguard_audit_logs.csv",
            mime="text/csv",
            width="stretch",
        )
        d2.download_button(
            "Download Audit Log (JSON)",
            data=json.dumps(load_audit_logs(DATA_DIR), indent=2).encode("utf-8"),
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
