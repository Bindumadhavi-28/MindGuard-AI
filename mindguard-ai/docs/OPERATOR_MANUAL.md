# Operator Manual — MindGuard AI (Streamlit Dashboard)

## 1. Purpose & Safety Rules
**MindGuard AI** is a decision-support prototype for institutional Mental Wellness Crisis Response SOP operations.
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
  - **Escalated / Urgent (Unresolved)**
  - **Pending Cases**
- Shows **Recent Scenario Activity**, **Recent Audit Events**, **Agent Workflow Status**, and the **Human Review & Case Resolution** panel.

### 2. Scenario Assessment
1. Choose a **Scenario Category** (`Emotional Distress`, `Emergency Escalation`, `Hostel / Peer Safety`, `Academic & Preventive`, or `General Support`).
2. Enter a **fictional** description (or click one of the 3 synthetic sample loader buttons).
3. Click **`Run Assessment`**.
4. Review the 5-agent execution steps, retrieved SOP sections, source-supported vs. generated guidance, and mandatory disclaimers.
   - If explicit self-harm or imminent danger indicators are present, a **red emergency instruction banner** appears immediately instructing you to involve a qualified human and follow the organization's emergency escalation procedure.

### 3. Human Review & Case Resolution Rules
Newly assessed cases start as **`Pending`** (or **`Open (Escalation Required)`** for urgent safety cases). To close a case as **`Resolved`**, an operator must complete all mandatory fields:
- **Assigned Support Person** (non-empty)
- **Escalated** (`Yes` required if the case requires escalation)
- **Escalation / Resolution Documentation** (non-empty)
- **Qualified Human Review Completed** (`Yes`)

If any field is missing when selecting `Resolved`, the system blocks closure, keeps the case `Pending` / `Open (Escalation Required)` / `Escalated (Pending Review)`, logs a `Blocked` audit event, and lists the missing fields.

### 4. AI Agent Workflow
Inspect the role of each of the 5 agents (`Intake`, `Safety Triage`, `SOP Retrieval`, `Response`, `Final Review`) and their latest status.

### 5. SOP Knowledge Base
- Search SOP documents using TF-IDF + keyword matching.
- Upload sample `.txt` or `.pdf` documents (automatically tagged `Unverified Uploaded Document`).
- View full metadata (`Document Title`, `Issuing Organization`, `Publication Date`, `Section Reference`, `URL`, and `Retrieved Text`).

### 6. Audit Logs
- Filter audit events by **Agent Name**, **Execution Status**, or **Mode** (`Mock` / `LLM`).
- Download filtered logs as **CSV** or raw logs as **JSON**.

---

## 4. Switching Between Mock Mode and Optional Groq LLM Mode
- **Mock Mode (Default):** Deterministic offline simulation, clearly badged `Mock Mode (Simulated)`.
- **Optional Groq LLM Mode:** Add `GROQ_API_KEY=...` to `.env` (or `.streamlit/secrets.toml`) and toggle **Mock Mode** OFF in the sidebar. If the API call fails, click **`Switch Back to Mock Mode`** on screen.
