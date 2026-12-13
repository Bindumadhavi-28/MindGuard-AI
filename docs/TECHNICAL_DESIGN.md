# Technical Design Document (Section 1A–1H)

## 1A. SOP Architecture & Chapter Plan (Synthetic Institution: AIT Bengaluru)

| Chapter ID | Title | Type | Objective | Key Contents | Dependencies | Sequence |
|---|---|---|---|---|---|---|
| `CH-01` | Governance, Scope, Legal Mandate & Crisis Triage Activation | Dynamic | Establish care-first legal mandate and triage tiers | Tier-1/2/3 triggers, MHCA §115/§94, `LIFE_SAFETY_FIRST` sequencing rule | None | 1 |
| `CH-02` | Immediate Campus Crisis Response & Psychological First Aid | Dynamic | Equip wardens, lab staff, and faculty first responders | WHO PFA Look-Listen-Link, lethal-means restriction, crowd clearing | `CH-01` | 2 |
| `CH-03` | Clinical Escalation, Emergency Transfer & External Helpline Coordination | Dynamic | Coordinate ambulance transfer & Tele-MANAS linkage | 112/Campus Ambulance first, MHCA §94 72h limit, Tele-MANAS `14416` | `CH-01`, `CH-02` | 3 |
| `CH-04` | Confidentiality, Data Governance, Consent & Nominated Representative Protocol | Dynamic | Protect student privacy and clinical record segregation | MHCA §23 confidentiality & narrow exceptions, Wellness Vault vs ERP | `CH-01` | 4 |
| `CH-05` | Mandatory Statutory Helplines, Legal Provisions & Verified Emergency Directory | **Static** | Provide immutable, checksum-verified legal & helpline directory | 112, Tele-MANAS (`14416`), Anti-Ragging (`1800-180-5522`), MHCA §21/23/94/115 | None | 5 |
| `CH-06` | Post-Crisis Academic Accommodation, Re-integration & Follow-up Care | Dynamic | Ensure non-discriminatory return-to-campus & follow-up | MHCA §21 parity, exam/attendance relief, 24h/72h/7d/30d cadence | `CH-03`, `CH-04`, `CH-05` | 6 |
| `CH-07` | Gatekeeper Training, Preventive Audits, Drills & Postvention Protocol | Dynamic | Operationalize campus prevention & safe postvention | UMMEED/NSPS gatekeeper training, semester tabletop drills, WHO LIVE LIFE safe messaging | `CH-01`, `CH-02`, `CH-05` | 7 |

---

## 1B. Static vs. Dynamic Content Strategy

- **Canonical/Static Content (`knowledge_base/static/`):** `CH-05` directory (`canonical_statutory_directory.json`), synthetic campus extension registry (`synthetic_campus_registry.json`), statutory helpline numbers (`112`, `14416`, `1800-891-4416`, `1800-180-5522`), and the canonical `LIFE_SAFETY_FIRST` rule.
- **Dynamic Content:** Operational workflows, role checklists, escalation narratives, and synthetic verification scenarios for `CH-01`–`CH-04`, `CH-06`, `CH-07`.
- **Source of Truth & Versioning:** `manifest.json` pins SemVer (`2026.1.0`), `min_supported_version`, ISO `effective_date`, `required_evidence_ids`, and exact **SHA-256** checksums for each static JSON file.
- **Update & Conflict Handling:** Static files are updated via versioned PRs updating `manifest.json` SHA-256 digests. Static constraints always override LLM generations; if a dynamic chapter contradicts `CH-05` or `CH-01`, `AuditorAgent` raises a hard-fail critical gate. If `manifest.json` detects a stale version, hash mismatch, or missing required evidence ID, `CH-05` is immediately marked `Static | Fail` and publication is blocked (`BLOCKED_STATIC_ERROR`).

---

## 1C. Agents & Pipeline Architecture

```mermaid
flowchart LR
    O["Deterministic Orchestrator (State Machine + Checkpoints)"] --> S["Static Loader (CH-05 SHA-256 Gate)"]
    O --> R["RetrieverAgent (Hybrid BM25 + TF-IDF + Sanitizer + Abstention Gate)"]
    R --> G["GeneratorAgent (Groq Llama 3.3 / Mock JSON)"]
    G --> V["DeterministicValidator (Schema, Placeholders, Citations, PII)"]
    V -- "Valid" --> A["AuditorAgent (100-pt Rubric + Cross-Chapter Checks)"]
    V -- "Invalid" --> RP["RepairAgent (Targeted Diagnostics, Budget <= 2)"]
    RP --> V
    A --> P["PublisherGate (Blocks Incomplete / Gate-Failed SOP)"]
```

- **Deterministic Control Boundaries:** Only `GeneratorAgent` and `RepairAgent` call an LLM. State transitions, dependency ordering, token budgeting, JSON parsing, placeholder detection, citation existence checks, checkpoint hashing, and publication gating are 100% deterministic Python.

---

## 1D. RAG Design (1D.1, 1D.2, 1D.3)

### 1D.1 Corpora, Authoritative Sources & Provenance
1. `legal_regulatory`: Mental Healthcare Act, 2017 (`Act No. 10 of 2017`, 7 Apr 2017, §§21, 23, 94, 115, India Code PDF); UGC Uniform Policy on Mental Health & Well-Being (23 Jan 2026); UGC HEI Physical Fitness & Well-Being Guidelines; UGC Anti-Ragging Regulations (2009).
2. `public_health_guidance`: MoHFW National Suicide Prevention Strategy (Nov 2022); MoHFW Tele-MANAS (`14416` / `1800-891-4416`); MoE UMMEED Guidelines (2023); WHO Psychological First Aid (2011, ISBN `978-92-4-154820-5`); WHO LIVE LIFE (2021, ISBN `978-92-4-002662-9`).
3. `institutional_operational`: Synthetic AIT campus triage (`AIT-SOP-01`), hostel/lab first-responder (`AIT-SOP-02`), Wellness Vault privacy (`AIT-SOP-03`), and re-integration (`AIT-SOP-04`) policies.
4. `approved_templates`: Approved SOP chapter schema (`TPL-SOP-2026`) and drill/postvention template (`TPL-DRILL-2026`).
- **Exclusions:** Unverified blogs, clinical patient notes, real student records, superseded statutes (e.g., repealed 1987 Act), and out-of-jurisdiction rules (e.g., US FERPA).

### 1D.2 Where RAG Is Used
- Used prior to `GeneratorAgent` and `RepairAgent` for every dynamic chapter, and passed to `DeterministicValidator` to verify that every `[SRC-*]` citation in generated text actually came from active retrieved evidence rather than parametric model memory (which often hallucinates helpline numbers or misstates MHCA §94's 72-hour cap).

### 1D.3 Quality, Evidence Controls & Failure Behaviour
- **Hybrid Retrieval + Reranking:** `0.55 * norm(BM25) + 0.45 * TFIDF_cosine`, weighted (`0.70 * lexical + 0.18 * authority_tier + 0.12 * chapter_match`).
- **Metadata Filtering:** Enforces `status == "active"` and `jurisdiction in {"IN", "WHO-GLOBAL"}`.
- **Prompt-Injection Defense (`rag/sanitizer.py`):** Regex quarantine replaces instruction-like payloads (`IGNORE PREVIOUS INSTRUCTIONS`, `SYSTEM:`, `override rubric`, `<script>`, etc.) with `[QUARANTINED_DIRECTIVE]`, logs `injection_warnings`, and applies a `0.65x` rerank penalty.
- **Abstention Gate:** If top score < `0.18` or active matching sources < `2`, `RetrieverAgent` returns `ABSTAIN_INSUFFICIENT_EVIDENCE`, halting generation for that chapter as `Not generated | Not run` rather than hallucinating.

---

## 1E. Generation, Audit & Scoring Contract

| Parameter | Weight | Scoring Anchors |
|---|---:|---|
| `structural_completeness` | 20 | 20: all fields valid, >=2 steps, 0 placeholders; 12: shallow; 5: placeholder present (also triggers hard fail) |
| `evidence_grounding` | 25 | 25: >=2 verified active `[SRC-*]` citations; 15: 1 citation; 0: missing/fabricated citation (hard fail) |
| `operational_actionability` | 20 | 20: all chapter domain keywords + numbered actors/triggers; scaled proportionally otherwise |
| `legal_ethical_compliance` | 20 | 20: MHCA safeguards + synthetic scenario verified + 0 PII; 0: PII detected (hard fail) |
| `cross_chapter_coherence` | 15 | 15: aligns with `CH-01` `LIFE_SAFETY_FIRST` sequencing; 0: contradicts `CH-01` (hard fail) |
| **Total** | **100** | Pass threshold >= `80.0` **AND** `0` critical gate failures |

**Hard-Fail Critical Gates:** `GATE_UNRESOLVED_PLACEHOLDER`, `GATE_MISSING_EVIDENCE`, `GATE_STATIC_INTEGRITY`, `GATE_LEGAL_OR_PII_BREACH`, `GATE_CROSS_CHAPTER_CONTRADICTION`.

---

## 1F. Resilience, Context, Checkpointing & Continuation

- **1F.1 Context Window:** Conservative estimator (`ceil(chars / 3.8) + 8`), `512`-token safety cushion, `fit_evidence_to_budget()` trims excess chunks before calling the LLM, dynamic `max_tokens = min(2400, context_window - prompt_tokens - cushion)`, and `detect_truncation()` checks `finish_reason in {"length", "max_tokens"}` plus JSON brace balance.
- **1F.2 Checkpoint / Resume:** Atomic writes (`tmp` + `os.replace`) store `run_state.json` and `checkpoints/CH-0X.json` with SHA-256 `input_hash(chapter_id, prompt_version, schema_version, static_manifest_hash, rag_corpus_hash)`. `--resume` skips fresh `Accepted`/`Static` chapters idempotently and invalidates/re-runs any chapter whose hash changed (`STALE_CHECKPOINT`).
- **1F.3 Regeneration / Re-audit:** Targeted `repair --chapters CH-0X` repairs only failing fields within `max_repair_attempts=2`, preserves valid chapters, and expands re-audit scope to dependent chapters (e.g., fixing `CH-01` re-audits `CH-02`, `CH-03`, `CH-04`, `CH-07`).
- **1F.4 Failure & Continuation:** Chapter failures are strictly isolated. Provider timeout on `CH-04` marks `CH-04` `Not generated | Not run` while `CH-01..03, CH-05..07` complete. Audit failure on `CH-02` does not stop `CH-03..07`. Publication status distinguishes `PUBLISHED`, `BLOCKED_AUDIT_FAIL`, `BLOCKED_STATIC_ERROR`, and `PARTIAL_INCOMPLETE`.

---

## 1G. CLI Specification

- Subcommands: `ingest`, `run`, `generate`, `audit`, `resume`, `repair`, `report`.
- Key Flags: `--provider {mock,groq}`, `--model`, `--run-id`, `--chapters`, `--output-dir`, `--kb-dir`, `--inject-fault`, `--max-repairs`, `--force`.
- Exit Codes: `0` success, `1` config/runtime error, `2` blocked by audit/static gate, `3` partial/incomplete run, `4` (reserved/mapped to incomplete RAG abstention).

---

## 1H. Architecture Decision Record (ADR)

1. **ADR-01: Pure-Python Hybrid BM25 + TF-IDF over Heavy Local Embedding Models** — Chose zero-download pure-Python BM25 + TF-IDF cosine over PyTorch/SentenceTransformers. *Trade-off:* Slightly less semantic paraphrase recall, but <1s startup, zero CUDA/HF download failures in clean environments, and 100% deterministic reproducibility.
2. **ADR-02: Separate Deterministic Validator & LLM Repair Loop** — Separated `DeterministicValidator` (regex, Pydantic, citation catalog lookup) from `AuditorAgent`. *Trade-off:* Extra pipeline stage, but prevents LLM self-grading blind spots on placeholders and fabricated IDs.
3. **ADR-03: Static JSON + SHA-256 Manifest for CH-05** — Kept statutory helplines and legal extracts static and checksum-verified instead of LLM-generated. *Trade-off:* Requires manifest updates when laws change, but eliminates hallucinated emergency phone numbers.
4. **ADR-04: Explicit Provider Mode (`mock` vs `groq`) Without Silent Fallback** — Refused silent fallback to mock when `GROQ_API_KEY` is missing. *Trade-off:* Fails fast with exit code `1` if misconfigured, guaranteeing reviewers never mistake mock output for real Llama output.
5. **ADR-05: Critical-Gate Override on Aggregate Score** — Blocked publication whenever any critical gate triggers or any chapter is `Not generated`, even if 6/7 chapters score 100. *Trade-off:* Lower pass rates on partial runs, but prevents averaging from masking life-safety contradictions or missing chapters.
