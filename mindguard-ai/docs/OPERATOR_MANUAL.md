# Operator Manual — MindGuard AI (Streamlit Dashboard)

## 1. Purpose & Safety Rules
**MindGuard AI** is a multi-domain institutional response decision-support prototype. Users enter a fictional scenario description; the workflow automatically classifies it and looks for relevant SOPs across supported wellness and operational domains.
- **Synthetic Scenarios Only:** Never enter real student, patient, or personal names, emails, phone numbers, or ID numbers.
- **No Clinical Diagnosis:** The system does not diagnose conditions, assign clinical risk scores, or declare any individual safe.
- **Mandatory Human Oversight:** Qualified human review is required before any case can be marked `Resolved`.

---

## 2. Launching the Dashboard (Windows PowerShell)

```powershell
cd "c:\Users\bindh\Downloads\Mental Wellness Crisis Response SOP Pipeline\mindguard-ai"
streamlit run app.py
```

By default, **Mock Mode** is turned **ON** in the left sidebar—no API key or internet connection is required.

---

## 3. Using Each Sidebar Page

### 1. Dashboard
- Displays real-time counts computed from `data/scenarios.json`:
  - **Total Scenarios Processed**
  - **Resolved Cases**
  - **Escalation Required / Unresolved**
  - **Pending Cases**
- Shows **Recent Scenario Activity**, **Recent Audit Events**, **Agent Workflow Status**, and the **Human Review & Case Resolution** panel.

### 2. Scenario Assessment
1. Enter a **fictional scenario description**. The category is detected automatically; optional notes may provide context.
2. Click **`Run Assessment`**.
3. Review the dynamically generated Operational Procedure output:
   - **Scenario Summary** & **Identified Concern**
   - **Immediate Action** (who should respond first, what to do, what to avoid, immediate support required)
   - **Detailed Operational Procedure** & **Responsible Person for Each Step** (including per-step escalation conditions)
   - **Communication and Escalation**
   - **SOP References** (with KB validation and clearly identified missing institutional policies)
   - **Follow-up Actions**, **Human Review Status**, **Safety Disclaimer**, and **Download Assessment Report (PDF)**
   - **Parameter Evaluation (100 Marks)**, generated inside this same five-agent workflow after Final Review, with an eight-parameter score table and one consolidated structured JSON response (also downloadable as JSON). The parameters are Domain Classification (15), Incident Classification (10), SOP Relevance (15), Safety Assessment (15), Escalation Decision (15), First Responder Selection (10), Grounding Validation (10), and Response Completeness (10).
   - Scenario-specific expected criteria are maintained independently for the synthetic scenario set. Unknown criteria are **NOT EVALUATED**; grounding without relevant approved institutional SOP evidence is **NOT VALIDATED**. Those marks are excluded from the available score, and the final result remains **PROVISIONAL – EVALUATION INCOMPLETE** while any parameter is unevaluated. Incomplete assessments show the evaluated parameter count and obtained/available marks only; they do not display an overall percentage or a score out of 100. Only a complete eight-parameter evaluation receives a final category and overall score.
   - Escalation required, escalation initiated, human handoff completed, and responder acknowledgment are reported as distinct states. A required escalation does not imply a completed handoff.
   - If explicit self-harm or imminent danger indicators are present, a **red emergency instruction banner** appears immediately instructing you to involve a qualified human and follow the organization's emergency escalation procedure.
   - If the scenario domain is uncertain or no relevant SOP is available, the result flags the uncertainty or missing policy for qualified human review; it does not invent an institutional policy.

### 3. Human Review & Case Resolution Rules
Newly assessed cases start as **`Pending`** (or **`Open (Escalation Required)`** for urgent safety cases). The Human Review & Case Resolution panel automatically selects the newly created Scenario ID after every assessment. To close a case as **`Resolved`**, an operator must complete all mandatory fields:
- **Assigned Support Person** (non-empty)
- **Escalation Initiated** (record the documented action separately from a completed handoff)
- **Human Handoff Completed** (requires receiving responder/role, ISO-8601 date and time, communication channel, acknowledgement, and meaningful handoff notes)
- **24-Hour Follow-up Status** and **7-Day Follow-up Status** (both must be `Completed` before resolution; other statuses keep the case open)
- **Reviewer identity and authority**, plus meaningful human-review notes
- **Resolution documentation** (and escalation handoff details when escalation is required)
- **Qualified Human Review Completed** (`Yes`)

If handoff evidence is incomplete, the system will not record `Human Handoff Completed: Yes`. The case remains `Open (Escalation Required)` or `Escalation Initiated (Handoff Pending)`. If any closure requirement is missing when selecting `Resolved`, closure is blocked and the missing requirements are listed. Historical records without explicit handoff fields show `Not Recorded`; the legacy `Escalated` flag is not treated as proof of a completed handoff.

### 4. AI Agent Workflow
Inspect the role of each of the 5 agents (`Intake`, `Safety Triage`, `SOP Retrieval`, `Response`, `Final Review`) and their latest status.
Parameter scoring runs after these agents within Scenario Assessment; there is no separate evaluation page or workflow.

### 5. SOP Knowledge Base
- Search SOP documents using TF-IDF + keyword matching.
- Upload sample `.txt` or `.pdf` documents (automatically tagged `Unverified Uploaded Document`).
- View full metadata (`Document Title`, `Issuing Organization`, `Publication Date`, `Section Reference`, `URL`, and `Retrieved Text`).

### 6. Audit Logs
- Filter cases and structured JSON audit events by **Scenario ID**, **Category**, **Pending / Lifecycle Status**, **Escalation Status**, **Completed Cases**, **Event Name**, **Agent Name**, or **Execution Status**.
- Inspect complete raw JSON audit records grouped by Scenario ID directly in the UI.
- Download filtered logs as **CSV** or complete raw logs as **JSON**.

---

## 4. Switching Between Mock Mode and Optional Groq LLM Mode
- **Mock Mode (Default):** Deterministic offline simulation, clearly badged `Mock Mode (Simulated)`.
- **Optional Groq LLM Mode:** Add `GROQ_API_KEY=...` to `.env` (or `.streamlit/secrets.toml`) and toggle **Mock Mode** OFF in the sidebar. If the API call fails, click **`Switch Back to Mock Mode`** on screen.
