# Developer Manual — MindGuard AI

## 1. Architecture Overview

`mindguard-ai/` separates UI rendering (`app.py`), agent logic (`agents/`), backend services (`services/`), and knowledge storage (`knowledge_base/`, `data/`).

```text
mindguard-ai/
├── app.py                        # Streamlit 6-page dashboard & session state
├── agents/
│   ├── intake_agent.py           # Input length check, PII guard, Scenario ID generator
│   ├── safety_triage_agent.py    # Conservative keyword triage (never declares safe/low-risk)
│   ├── sop_retrieval_agent.py    # Connects Safety Triage output to RetrievalService
│   ├── response_agent.py         # Delegates to LLMService (Mock default or Groq)
│   └── final_review_agent.py     # Grounding/citation checks, closure validator, disclaimers
├── services/
│   ├── retrieval_service.py      # scikit-learn TF-IDF + keyword overlap + TXT/PDF parser
│   ├── llm_service.py            # Deterministic Mock Mode + Groq SDK integration
│   ├── audit_service.py          # Python `logging` + JSON/CSV persistence + resolution updates
│   └── workflow_service.py       # Executes Agents 1–5 sequentially with per-step audit logs
├── knowledge_base/sample_sop.json
├── data/                         # Runtime JSON/log persistence (gitignored except .gitkeep)
└── tests/                        # Unit & Streamlit UI AppTest suite
```

---

## 2. Agent Contracts & Data Flow

1. **`run_intake_agent(scenario_description, category, notes, scenario_id)`**
   - Rejects descriptions `< 10` characters or containing real personal PII (`detect_personal_data()`).
   - Returns `{scenario_id, category, normalized_description, notes, combined_query, status}`.
2. **`run_safety_triage_agent(intake_data)`**
   - Scans for `IMMINENT_INDICATORS_RE` (self-harm/suicide/imminent danger) and `SAFETY_CONCERN_RE` (distress/ragging/isolation).
   - Always sets `human_review_required = True`. Never outputs diagnoses, clinical risk scores, or `"safe"`/`"low risk"` labels.
3. **`run_sop_retrieval_agent(intake_data, triage_data, kb_path, extra_docs, top_k)`**
   - Calls `load_sop_documents()` and `search_sop_documents()` (`TfidfVectorizer` + `cosine_similarity` weighted `0.75` + keyword overlap `0.25`).
4. **`run_response_agent(intake_data, triage_data, retrieval_data, mock_mode, model_name)`**
   - In Mock Mode (`mock_mode=True`), produces deterministic `[SIMULATED]` guidance.
   - In LLM Mode (`mock_mode=False`), reads `GROQ_API_KEY` from environment / `st.secrets` and requests strict JSON grounded in retrieved SOP passages.
5. **`run_final_review_agent(intake_data, triage_data, retrieval_data, response_data)`**
   - Verifies inline `[SOP-*]`/`[REF-*]` citations exist in `retrieved_sections`, flags unsafe `"safe"`/`"low risk"` phrasing, sets initial `case_status` (`Open (Escalation Required)` or `Pending`), and attaches `MANDATORY_DISCLAIMER`.

---

## 3. Case Resolution State Machine (`validate_case_resolution`)

Implemented in `agents/final_review_agent.py` and enforced both on load (`load_scenarios()`) and update (`update_case_resolution()`):
- **`Open (Escalation Required)`:** `requires_escalation=True` and `escalated="No"`.
- **`Escalated (Pending Review)`:** `escalated="Yes"`, but missing `assigned_support_person`, `escalation_details`, or `human_review_completed="Yes"`.
- **`Pending`:** Non-urgent case missing any mandatory closure field.
- **`Resolved`:** Permitted **only** when `workflow_completed=True`, `assigned_support_person` is non-empty, `human_review_completed="Yes"`, `escalation_details` is non-empty, and (if `requires_escalation`) `escalated="Yes"`.

---

## 4. Extending & Testing

- **Add SOP entries:** Append JSON objects to `knowledge_base/sample_sop.json` with `doc_id`, `title`, `issuing_organization`, `publication_date`, `section_reference`, `url`, `verification_status`, `category`, and `text`. Never fabricate official URLs or statutory citations.
- **Run tests (zero API keys required):**
  ```powershell
  cd mindguard-ai
  python -m unittest discover -s tests -v
  ```
