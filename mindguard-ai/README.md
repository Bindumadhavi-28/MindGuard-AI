# MindGuard AI — Multi-Domain Institutional Response SOP Pipeline

A modular, decision-support prototype built with **Python**, **Streamlit**, **Pandas**, **scikit-learn (TF-IDF)**, and optional **Groq LLM** integration. Users provide a fictional scenario description; the five-agent workflow classifies its domain, triages explicit safety concerns, retrieves relevant SOPs, and drafts a scenario-specific procedure for human review.

> **Important Safety Notice:** MindGuard AI is strictly a **decision-support prototype using synthetic scenarios only**. It does **not** diagnose people, replace qualified mental health professionals, determine that a person is safe, or autonomously manage real emergencies.

---

## 1. Problem Statement & Design Decisions

Educational and organizational responders need quick, consistent access to Standard Operating Procedures (SOPs) without relying on ungrounded AI memory. Scenarios may involve wellness, academic, financial, digital privacy, laboratory, fire, or other institutional concerns. MindGuard AI separates deterministic safety checks, SOP retrieval, and human-review enforcement from optional LLM text synthesis:

- **Description-Only Intake:** Users enter a fictional scenario and optional notes; the workflow detects the domain and relevant context instead of requiring a category selection. Uncertain classification is flagged for qualified review.
- **Domain-Specific Retrieval:** SOP search is constrained by detected scenario context. Missing institutional policies are identified rather than invented, and each procedure step is checked against retrieved passages.
- **Mock Mode Enabled by Default:** Reviewers can run every page and test without any API credentials.
- **Conservative Safety Policy:** Absence of explicit crisis keywords never proves safety. Every scenario routes to qualified human review and never receives a "safe" or "low-risk" label.
- **Clear Source Separation:** Sample institutional SOPs are explicitly labeled as **Fictional Demonstration Samples** (`SOP-FICTIONAL-*`), while verified public references (`MHCA 2017`, `Tele-MANAS`, `WHO PFA`, `MoE UMMEED`) include exact dates, sections, and URLs.
- **Integrated Evaluation:** The existing five-agent workflow is followed by an eight-parameter, 100-mark evaluation displayed after the operational procedure and before the single structured JSON response in Scenario Assessment. No separate evaluation page or scenario workflow is used. Missing independent expectations or approved SOP evidence yields a provisional result, not a passing assumption; any percentage is explicitly based on available evaluated marks.

---

## 2. Architecture & Agent Responsibilities

```text
User Input (Fictional Scenario)
   │
   ▼
[1. Intake Agent] ─────────► Validates text, blocks real PII, creates a shared Pydantic scenario assessment
   │
   ▼  (all agents consume the same assessed facts and evidence)
[2. Safety Triage Agent] ──► Evaluates urgency, explicit safety indicators, and human escalation
   │
   ▼
[3. SOP Retrieval Agent] ──► Domain-compatible passage retrieval with source-authority checks
   │
   ▼
[4. Response Agent] ───────► Mock Mode (default) or Groq Llama operational summary
   │
   ▼
[5. Final Review Agent] ───► Checks domain/procedure relevance, source integrity, completeness, and human review
   │
   ▼
[Integrated Parameter Evaluation] ► Scores the five-agent result against independent expectations
   │                              ► Adds the eight-parameter score and consolidated JSON to Scenario Assessment
   ▼
Dashboard / Assessment Result + Local Audit Logs (JSON + CSV + Python logging)
```

---

## 3. Technology Stack

- **UI:** Streamlit (`app.py`)
- **Data Display & Export:** Pandas (`audit_service.py`)
- **Retrieval:** `scikit-learn` `TfidfVectorizer` + `pypdf` for TXT/PDF uploads (`retrieval_service.py`)
- **LLM (Optional):** Groq Python SDK (`llm_service.py`) + deterministic Mock Mode
- **Logging & Persistence:** Python `logging` + local JSON (`data/audit_logs.json`, `data/scenarios.json`)
- **Testing:** `pytest` (`tests/test_agents.py`, `tests/test_retrieval.py`)

---

## 4. Project Structure

```text
mindguard-ai/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── agents/
│   ├── __init__.py
│   ├── scenario_assessment.py   # Validated shared context, evidence, classification, and urgency
├── intake_agent.py
│   ├── safety_triage_agent.py
│   ├── sop_retrieval_agent.py
│   ├── response_agent.py
│   └── final_review_agent.py
├── knowledge_base/
│   └── sample_sop.json
├── services/
│   ├── __init__.py
│   ├── llm_service.py
│   ├── retrieval_service.py
│   ├── audit_service.py
│   └── workflow_service.py
├── data/
│   └── .gitkeep
├── tests/
│   ├── __init__.py
│   ├── test_agents.py
│   └── test_retrieval.py
└── ai_interaction_log/
    └── README.md
```

---

## 5. Installation & Running on Windows

```powershell
cd "mindguard-ai"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

# Run the Streamlit app (Mock Mode is ON by default — no API key needed)
streamlit run app.py
```

### Enabling Optional Groq LLM Mode
1. Edit `.env` and set `GROQ_API_KEY=your_key_here` (or add it to `.streamlit/secrets.toml`).
2. In the app sidebar, toggle **Mock Mode** OFF. If the API call fails, the UI displays an error and offers a button to switch back to Mock Mode.

---

## 6. Testing Instructions

Tests require **zero API keys**:
```powershell
pytest -v
```
*(Or `python -m pytest -v`.)*

---

## 7. Safety Limitations, Known Limitations & Future Improvements

- **Safety Limitations:** Not a diagnostic tool, clinical risk calculator, or emergency dispatch system. All safety-critical or uncertain outputs require qualified human review.
- **Known Limitations:** Scenario classification and passage relevance checks use deterministic evidence rules; they do not establish semantic certainty. The knowledge base has no approved institutional SOP coverage for several operational domains. Such cases are marked incomplete with grounding Not Validated and require a local policy owner to confirm applicable procedures. Local JSON storage is not a substitute for an authenticated, multi-user production database.
- **Future Improvements:** Role-based authentication for human reviewers, vector + cross-encoder reranking over larger verified policy repositories, and encrypted database-backed audit trails.
