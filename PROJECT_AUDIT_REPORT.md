# Project Audit Report — MindGuard AI (Mental Wellness Crisis Response SOP Pipeline)

**Context:** Applied AI / Python Engineering Internship Assessment (Johan Brown Publishing Private Limited)  
**Audit Date:** 2026-12-14  
**Project Root:** `c:\Users\bindh\Downloads\Mental Wellness Crisis Response SOP Pipeline`  
**Primary Streamlit App:** `mindguard-ai/` (with complementary CLI & Flask SOP Pipeline in `src/sop_pipeline/`)

---

## 1. Overall Project Status

**STATUS: COMPLETED & VERIFIED (Mock Mode + Backend Safety + UI + Documentation + Automated Tests)**  
All core requirements across the Streamlit MindGuard AI dashboard (`mindguard-ai/`), 5-agent workflow, conservative safety triage, case resolution & escalation gating, TF-IDF SOP retrieval, audit logging, and automated testing passed verification after Phase 3 & Phase 4 remediation.

---

## 2. Completed Requirements (Verified by Inspection & Execution)

### A. Core Dashboard (`mindguard-ai/app.py`)
- **COMPLETED:** Dark indigo sidebar + light lavender/white cards + purple/blue accents load cleanly (`AppTest` verified zero exceptions across all 6 pages).
- **COMPLETED:** All 6 sidebar pages work (`Dashboard`, `Scenario Assessment`, `AI Agent Workflow`, `SOP Knowledge Base`, `Audit Logs`, `Project Information`).
- **COMPLETED:** Summary KPI cards (`Total Scenarios Processed`, `Resolved Cases`, `Escalated / Urgent (Unresolved)`, `Pending Cases`, plus SOP count, human reviews required, workflow runs) compute dynamically from `data/scenarios.json` (starting at `0` on a clean install).
- **COMPLETED:** Mock Mode is enabled by default in sidebar and executes without API credentials.

### B. Five AI Agents (`mindguard-ai/agents/`)
- **COMPLETED:** Each agent runs actual Python logic and passes structured dictionaries forward:
  1. `intake_agent.py`: Validates minimum length (`>=10` chars), blocks personal PII (`detect_personal_data()`), generates unique `SCEN-YYYYMMDD-XXXX`, normalizes text.
  2. `safety_triage_agent.py`: Conservative safety routing; flags imminent self-harm/danger (`IMMINENT_INDICATORS_RE`) and emotional distress/ragging (`SAFETY_CONCERN_RE`); **never** diagnoses, outputs clinical scores, or marks a scenario `"safe"` / `"low risk"`.
  3. `sop_retrieval_agent.py`: Queries `knowledge_base/sample_sop.json` + uploaded `.txt`/`.pdf` docs via `services/retrieval_service.py`.
  4. `response_agent.py`: Calls `services/llm_service.py` (Mock default or optional Groq) using retrieved passages and separates `source_supported_information` from `generated_suggestions`.
  5. `final_review_agent.py`: Enforces mandatory human-review flags, checks inline `[SOP-*]`/`[REF-*]`/`[SRC-*]` citations against `retrieved_sections`, flags `"safe"`/`"low risk"` claims, and attaches `MANDATORY_DISCLAIMER` and `EMERGENCY_INSTRUCTION`.

### C. Case Management and Escalation (`final_review_agent.py`, `audit_service.py`, `workflow_service.py`)
- **COMPLETED:** Tested and verified all 6 validation scenarios:
  - Normal/non-urgent scenario starts as **`Pending`** (never auto-`Resolved`).
  - Urgent scenario (`imminent_danger=True` or `Emergency Escalation`) starts as **`Open (Escalation Required)`**.
  - `requires_escalation=True` with `Escalated = No` blocks `Resolved` closure.
  - Empty `escalation_details` blocks closure.
  - Missing `assigned_support_person` keeps non-urgent cases **`Pending`** and urgent cases open.
  - Incomplete `human_review_completed` (`No`) keeps escalated cases in **`Escalated (Pending Review)`**.
  - Closure to **`Resolved`** succeeds **only** when `workflow_completed=True`, `assigned_support_person` is non-empty, `human_review_completed == "Yes"`, `escalation_details` is non-empty, and (when required) `escalated == "Yes"`.
  - Backend `load_scenarios()` re-validates persisted records on load so stale/incomplete records cannot appear as `Resolved`.

### D. SOP Knowledge Base (`knowledge_base/sample_sop.json`, `services/retrieval_service.py`)
- **COMPLETED:** Loads 4 clearly labeled fictional demonstration SOPs (`SOP-FICTIONAL-01`..`04`) and 4 verified public references (`REF-MHCA-2017-S115`, `REF-TELEMANAS-14416`, `REF-WHO-PFA-2011`, `REF-MOE-UMMEED-2023`) with `doc_id`, `title`, `issuing_organization`, `publication_date`, `section_reference`, `url`, `verification_status`, and `text`.
- **COMPLETED:** TF-IDF (`scikit-learn`) + keyword search works across default SOPs and session-uploaded `.txt`/`.pdf` files (`pypdf`), and retrieved passages flow into `Response Agent` and the Assessment Result view.

### E. Audit Logs (`services/audit_service.py`, `services/workflow_service.py`)
- **COMPLETED:** Logs explicit `Scenario Created`, all 5 agent actions, `Escalation Flagged` / `Escalation Event`, `Blocked` closure attempts, and `Case Closed` events with UTC timestamps, `execution_status`, and `Mode` (`Mock` / `LLM`) to both `data/audit_logs.json` and `data/mindguard_audit.log` (Python `logging`).
- **COMPLETED:** Filterable Pandas table with **CSV** and **JSON** download buttons on the `Audit Logs` page.

### F. Mock Mode & LLM Mode (`services/llm_service.py`)
- **COMPLETED:** Mock Mode runs offline deterministically across all 5 agents and labels outputs `[SIMULATED - MOCK MODE]`.
- **COMPLETED (with live API caveat noted in Section 8):** LLM Mode securely reads `GROQ_API_KEY` from `.env` / `st.secrets`, passes retrieved SOP passages as context, raises `LLMServiceError` cleanly when missing/failing, and provides a one-click `Switch Back to Mock Mode` button in `app.py`.

---

## 3. Partially Completed Requirements

- **Live Groq Cloud End-to-End Inference (`--provider groq` / Mock Mode OFF):** Code integration (`groq==1.7.0`), secret loading, context prompting, and missing-key error handling are implemented and unit-tested (`LLMServiceError` test passed), **but** live external API responses were not exercised during this audit because no real `GROQ_API_KEY` is configured in the environment.

---

## 4. Missing Requirements Found During Inspection & Remediated

| Finding During Phase 1–2 Inspection | Initial Status | Action Taken in Phase 3 & 4 | Current Status |
|---|---|---|---|
| `mindguard-ai/` lacked dedicated Operator & Developer Manuals | MISSING | Created `mindguard-ai/docs/OPERATOR_MANUAL.md` and `mindguard-ai/docs/DEVELOPER_MANUAL.md` | **COMPLETED** |
| `mindguard-ai/ai_interaction_log/` only had a short README | PARTIAL | Created `mindguard-ai/ai_interaction_log/AI_INTERACTION_LOG.md` documenting real prompts, iterations & fixes | **COMPLETED** |
| Audit log did not emit separate explicit `Scenario Created`, `Escalation Event`, and `Case Closed` records | PARTIAL | Added explicit events in `services/workflow_service.py` and `services/audit_service.py` | **COMPLETED** |
| `Final Review Agent` did not scan LLM text for fabricated inline citations or `"safe"`/`"low risk"` phrasing | PARTIAL | Added `CITATION_TAG_RE` and `UNSAFE_CLAIM_RE` checks in `agents/final_review_agent.py` | **COMPLETED** |
| Missing Streamlit UI tests and isolated `Response`/`Final Review`/LLM-error tests | PARTIAL | Added `tests/test_app_ui.py` (`AppTest`) and expanded `tests/test_agents.py` | **COMPLETED** |

---

## 5. Bugs Discovered

1. **Unresolved Escalated / Unassigned Cases Counted as `Resolved` (Earlier Dashboard Build):** Early `scenario.py` defaulted non-imminent cases to `Resolved` without checking `assigned_support_person`, `escalation_details`, or `human_review_completed`.
2. **Distress Wording Miss:** `MODERATE_RE` / `SAFETY_CONCERN_RE` originally missed terms like `"emotionally distressed"`, `"lonely"`, and `"unable to concentrate"`, routing academic distress to preventive tier instead of Moderate Emotional Distress.
3. **Windows File Lock in `audit_service.py`:** `logging.FileHandler` kept `mindguard_audit.log` open, causing `WinError 32` during `tempfile.TemporaryDirectory()` cleanup in tests.
4. **Streamlit Deprecation Warnings:** `app.py` used `use_container_width=True` (deprecated in Streamlit 1.64.0 after 2025-12-31).

---

## 6. Bugs Fixed

1. Implemented deterministic backend `validate_case_resolution()`, `update_case_resolution()`, and load-time re-validation in `mindguard-ai/agents/final_review_agent.py`, `mindguard-ai/services/audit_service.py`, and `src/sop_pipeline/scenario.py` so cases only become `Resolved` when all 6 rules pass.
2. Expanded `SAFETY_CONCERN_RE` (`mindguard-ai/agents/safety_triage_agent.py`) and `MODERATE_RE` (`src/sop_pipeline/scenario.py`) to catch `"distress*"`, `"lonely"`, `"stress*"`, and `"unable to concentrate"`.
3. Flushed, closed, and detached file handlers after each `log_audit_event()` write in `mindguard-ai/services/audit_service.py`.
4. Replaced all 10 `use_container_width=True` occurrences in `mindguard-ai/app.py` with `width="stretch"`, eliminating deprecation warnings in `AppTest`.

---

## 7. Tests Executed and Actual Results (Post-Final Edit)

1. **MindGuard AI Streamlit Suite (`cd mindguard-ai; python -m unittest discover -s tests -v`):**
   - **Observed Result:** `Ran 11 tests in 3.922s — OK` (`0` failures, `0` errors).
   - Covered:
     - `tests/test_agents.py` (8 tests): Intake normalization, empty/short rejection, real PII rejection, urgent self-harm escalation, conservative non-safe routing, end-to-end Mock Mode + `Scenario Created` audit logs, all 6 case resolution blocking/closure rules + `Escalated`/`Closed` audit events, `Response Agent` + `Final Review Agent` fabricated-citation/unsafe-claim flagging + `LLMServiceError` without key.
     - `tests/test_retrieval.py` (2 tests): TF-IDF metadata retrieval and `.txt` upload ingestion.
     - `tests/test_app_ui.py` (1 test): `streamlit.testing.v1.AppTest` navigating all 6 sidebar pages, Knowledge Base search, and Scenario Assessment rendering.
2. **Root SOP Pipeline & Flask Suite (`python -m unittest discover -s tests -v`):**
   - **Observed Result:** `Ran 17 tests in 4.165s — OK` (`0` failures, `0` errors), covering all 13 fault-injection requirements, CLI flows, and Flask endpoints.

---

## 8. Remaining Limitations

1. **`pytest` Binary Not Pre-Installed Globally:** Tests are `unittest.TestCase`-based (100% `pytest`-compatible) and executed via `python -m unittest`; installing `requirements.txt` inside a `.venv` enables `pytest -v`.
2. **Live Groq API Call Untested Without Key:** Requires user-provided `GROQ_API_KEY` in `.env` or `.streamlit/secrets.toml`.
3. **Lexical TF-IDF Retrieval & Local JSON Storage:** Retrieval uses `TfidfVectorizer` + keyword overlap rather than neural embeddings, and `data/*.json` storage is designed for single-user internship evaluation rather than concurrent multi-user production traffic.
4. **Uploaded Documents Are Session-Scoped:** `.txt`/`.pdf` uploads remain active in `st.session_state` for the current browser session and are tagged `Unverified Uploaded Document`.

---

## 9. Files Created or Modified During Audit & Remediation

- **Modified:**
  - `mindguard-ai/app.py` (replaced `use_container_width=True` with `width="stretch"`, added `Resolved` column, resolution form, and accurate KPIs)
  - `mindguard-ai/agents/final_review_agent.py` (added `validate_case_resolution()`, inline citation verification, unsafe-claim override)
  - `mindguard-ai/agents/safety_triage_agent.py` (expanded `SAFETY_CONCERN_RE`)
  - `mindguard-ai/services/workflow_service.py` (added `Scenario Created` & `Escalation Flagged` audit logs)
  - `mindguard-ai/services/audit_service.py` (added `update_case_resolution()`, load-time re-validation, explicit `Escalated` & `Closed` audit events, Windows file-lock handler cleanup)
  - `mindguard-ai/tests/test_agents.py` (added Response/Final Review grounding, LLM error, and audit event assertions)
- **Created:**
  - `mindguard-ai/tests/test_app_ui.py`
  - `mindguard-ai/docs/OPERATOR_MANUAL.md`
  - `mindguard-ai/docs/DEVELOPER_MANUAL.md`
  - `mindguard-ai/ai_interaction_log/AI_INTERACTION_LOG.md`
  - `PROJECT_AUDIT_REPORT.md` (this report)

---

## 10. Exact Commands to Run on Windows (PowerShell)

```powershell
# 1. Navigate to the MindGuard AI Streamlit project
cd "c:\Users\bindh\Downloads\Mental Wellness Crisis Response SOP Pipeline\mindguard-ai"

# 2. Run all 11 automated tests (no API key required)
python -m unittest discover -s tests -v

# 3. Launch the Streamlit MindGuard AI dashboard (Mock Mode is ON by default)
streamlit run app.py
```

*(For a fresh clean-environment setup with `pytest`: `python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt; pytest -v; streamlit run app.py`.)*

---

## 11. Final Steps Required Before Internship Submission

1. **Reset Runtime Test Data (Optional Clean Start):** Delete `mindguard-ai/data/*.json` and `mindguard-ai/data/*.log` (keeping `data/.gitkeep`) so evaluators open the Dashboard with `0` scenarios.
2. **Initialize Git & Push to GitHub:** Commit the repository (`git init`, `git add .`, `git commit -m "MindGuard AI SOP Pipeline"`), push to GitHub, and record the full commit hash (`git rev-parse HEAD`).
3. **Export AI Transcripts:** Place your exported conversation transcript archive inside `ai_interaction_log/` and include any shareable chat links in the submission form.
4. **Optional Live Groq Verification & Demo Video:** If desired, add a valid `GROQ_API_KEY` to `.env` (never commit `.env`), test toggling Mock Mode OFF once, record your 2–3 minute walkthrough video, and submit the form.
