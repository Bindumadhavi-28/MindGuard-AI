# Developer Manual — MindGuard AI

## 1. Architecture Overview

`mindguard-ai/` separates UI rendering (`app.py`), agent logic (`agents/`), backend services (`services/`), and knowledge storage (`knowledge_base/`, `data/`).

```text
mindguard-ai/
├── app.py                        # Streamlit 6-page dashboard & session state
├── agents/
│   ├── scenario_assessment.py    # Validated shared facts, evidence, domain, and urgency
│   ├── intake_agent.py           # Input validation, PII guard, ID generation, assessment creation
│   ├── safety_triage_agent.py    # Assessment-driven urgency and escalation (never declares safe)
│   ├── sop_retrieval_agent.py    # Domain-compatible passage retrieval and source authority
│   ├── response_agent.py         # Shared-context generation via Mock or optional Groq
│   └── final_review_agent.py     # Relevance, source integrity, completeness, and closure checks
├── services/
│   ├── retrieval_service.py      # Passage ranking, authority metadata, and TXT/PDF parser
│   ├── llm_service.py            # Deterministic Mock Mode + Groq SDK integration
│   ├── audit_service.py          # Python `logging` + JSON/CSV persistence + resolution updates
│   ├── workflow_service.py       # Executes Agents 1–5 sequentially, then integrated scoring and JSON assembly
│   ├── parameter_evaluation.py   # Scores actual workflow output against independent scenario expectations
│   └── scenario_rubric.py        # Builds deterministic criteria for uncatalogued scenario facts
├── knowledge_base/sample_sop.json
├── data/                         # Runtime JSON/log persistence (gitignored except .gitkeep)
└── tests/                        # Unit & Streamlit UI AppTest suite
```

---

## 2. Agent Contracts & Data Flow

1. **`run_intake_agent(scenario_description, category, notes, scenario_id)`**
   - Rejects invalid descriptions and real personal PII (`detect_personal_data()`); category is optional and does not override the description.
   - Creates a validated `ScenarioAssessment` with primary/secondary domains, incident, stated setting and people, roles, evidence spans, confidence, urgency, and missing information.
   - Passes the serialized shared assessment to downstream agents; downstream agents do not independently reclassify the scenario.
2. **`run_safety_triage_agent(intake_data)`**
   - Consumes the shared assessment for urgency, explicit safety indicators, responder recommendation, and escalation.
   - Always sets `human_review_required = True`. Uncertainty triggers qualified review but is not by itself an emergency; the agent never diagnoses or labels anyone safe.
3. **`run_sop_retrieval_agent(intake_data, triage_data, kb_path, extra_docs, top_k)`**
   - Filters candidate documents by assessed domain, ranks text passages, and removes passages whose actual content does not support that domain.
   - Preserves approval and provenance metadata. Fictional samples, public references, and unverified uploads are not treated as approved institutional SOPs.
   - Reports missing policy coverage; grounding is `Validated` only when relevant approved institutional SOP evidence exists.
4. **`run_response_agent(intake_data, triage_data, retrieval_data, mock_mode, model_name)`**
   - Generates the procedure from the same assessment and retrieved passages in both modes. Mock Mode is deterministic and does not claim policy validation without approved evidence.
   - Groq mode reads `GROQ_API_KEY` from env / `st.secrets` and requests structured JSON; generated claims remain subject to the same Final Review checks.
5. **`run_final_review_agent(intake_data, triage_data, retrieval_data, response_data)`**
   - Checks assessment/domain consistency, multi-signal scenario-to-procedure relevance, required sections and step fields, source existence and passage relevance, citation integrity, safety boundaries, and missing approved evidence.
   - Sets completeness and grounding independently; missing or unsupported evidence cannot be displayed as complete or validated. Mandatory qualified human review and the disclaimer remain in the result.
6. **Integrated post-review evaluation (`workflow_service.py`)**
   - Before response generation, the workflow resolves curated expectations by exact scenario description/variant (or explicit caller-supplied criteria). For an uncatalogued scenario, `scenario_rubric.py` creates a deterministic rubric from the validated intake description, evidence spans, risk indicators, domain profile, and locally qualified responder mapping. It does not read generated response text. Specific trigger facts can add or change expected actions; unclear or unsupported domains are marked limited rather than treated as fully known.
   - The evaluator compares the generated classification, response, selected responder, escalation decision, operational actions, and retrieved SOP evidence with the independently prepared criteria. Each saved result records the criteria, stable criteria ID, rubric version, action comparison, per-parameter expected/actual values, marks, and reasons. New criteria use rubric version `scenario-eval-v3`; curated dataset criteria remain the independently maintained records.
   - The eight parameters total 100 marks: Domain Classification (15), Incident Classification (10), SOP Relevance (15), Safety Assessment (15), Escalation Decision (15), First Responder Selection (10), Grounding Validation (10), and Response Completeness (10). Non-exact incident matches receive partial credit at most; generated output is never its own expected answer. Missing criteria and absent approved SOP evidence are `NOT EVALUATED` / `NOT VALIDATED` and excluded from obtained and available marks. Any unevaluated parameter makes the final result `PROVISIONAL – EVALUATION INCOMPLETE`; the UI shows evaluated-parameter count and obtained/available marks, but no overall percentage or score out of 100. Only a complete eight-parameter evaluation receives an overall score and category.
   - The JSON score summary includes total, available, and obtained marks; overall status; failed parameters; missing evidence; improvement recommendations; and critical failures. A critical failure prevents a `GOOD` result.
   - `build_final_json()` assembles scenario, safety, retrieval, responsibility, eight operational steps, parameter scores, and recommendations into the one response returned to Scenario Assessment. Required escalation, initiation, completed handoff, and acknowledgment are separate fields.
   - Every successful workflow return includes the stable result contract (`scenario_id`, `scenario`, `agent_results`, safety/retrieval/procedure sections, score fields, `final_json`, `final_answer`, `case_status`, and `human_review_required`). Incomplete review and missing SOP evidence are represented in that result rather than treated as workflow failure.
   - Streamlit session state can survive code reloads. The assessment page validates saved JSON, warns for older results without it, and continues displaying the available review rather than raising a missing-key exception. Starting a new assessment clears the prior result so a failed run cannot appear as the new result.

---

## 3. Structured JSON Audit Logging (`audit_service.py`)

Audit events preserve the scenario ID/category, classification and confidence, extracted context, triage rationale, retrieved source IDs/passages, grounding/completeness results, and human-review/resolution state alongside event, status, and mode fields. JSON updates use a lock and atomic replacement; existing legacy audit entries remain readable.

---

## 4. Case Resolution State Machine (`validate_case_resolution`)

Implemented in `agents/final_review_agent.py` and enforced both on load (`load_scenarios()`) and update (`update_case_resolution()`):
- **`Open (Escalation Required)`:** escalation is required and no initiation is recorded.
- **`Escalation Initiated (Handoff Pending)`:** an escalation action is documented, but no validated human handoff has been recorded.
- **`Escalated (Pending Review)`:** recipient, ISO-8601 handoff time, channel, acknowledgement, and meaningful handoff notes validate; mandatory review or follow-up remains.
- **`Pending`:** Non-urgent case missing any mandatory closure field.
- **`Resolved`:** Permitted only after the workflow, assigned support person, human-review identity and authority, meaningful review/resolution documentation, completed 24-hour and 7-day follow-ups, and required escalation handoff are recorded.

The legacy `escalated` field remains for compatibility and mirrors validated handoff completion for new records. It is never used by itself to infer that a handoff occurred. Pre-v3 resolved records remain preserved as historical records; missing initiation or handoff state is shown as `Not Recorded`.

---

## 4. Extending & Testing

- **Add SOP entries:** Append JSON objects to `knowledge_base/sample_sop.json` with `doc_id`, `title`, `issuing_organization`, `publication_date`, `section_reference`, `url`, `verification_status`, `category`, and `text`. Never fabricate official URLs or statutory citations.
- **Run tests (zero API keys required):**
  ```powershell
  cd mindguard-ai
  python -m unittest discover -s tests -v
  ```
