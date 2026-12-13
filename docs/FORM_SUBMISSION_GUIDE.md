# Google Form Submission & Presentation Guide

This guide contains ready-to-paste answers for **every section** of the assessment Google Form (`Pipeline & Agents — Applied AI / Python Engineering Internship`) plus a **live demo script** for presenting the project tomorrow.

---

## Section 1: Design the SOP and the Production Pipeline (30 points)

### 1A. SOP architecture and chapter plan
Seven-chapter Mental Wellness Crisis Response SOP for a synthetic engineering campus (*Apex Institute of Technology — AIT*):
1. **CH-01 (Dynamic, Seq 1, Deps: None):** *Governance, Scope, Legal Mandate & Crisis Triage Activation* — Tier-1/2/3 severity triggers, MHCA 2017 §115 non-punitive care duty, UGC Uniform Policy, and canonical `LIFE_SAFETY_FIRST` sequencing rule (112/medical stabilization before admin notification).
2. **CH-02 (Dynamic, Seq 2, Deps: CH-01):** *Immediate Campus Crisis Response & Psychological First Aid* — Hostel, lab, and classroom first-responder steps using WHO PFA (Look-Listen-Link) and WHO LIVE LIFE means restriction.
3. **CH-03 (Dynamic, Seq 3, Deps: CH-01, CH-02):** *Clinical Escalation, Emergency Transfer & External Helpline Coordination* — Ambulance transfer, MHCA §94 emergency care (72-hour cap, no ECT), and 24x7 Tele-MANAS (`14416`) linkage.
4. **CH-04 (Dynamic, Seq 4, Deps: CH-01):** *Confidentiality, Data Governance, Consent & Nominated Representative Protocol* — MHCA §23 confidentiality, narrow threat-to-life exceptions, and Wellness Vault segregation from academic ERP.
5. **CH-05 (Static, Seq 5, Deps: None):** *Mandatory Statutory Helplines, Legal Provisions & Verified Emergency Directory* — Checksum-verified static contacts (`112`, `14416`, `1800-180-5522`) and MHCA §§21/23/94/115 table.
6. **CH-06 (Dynamic, Seq 6, Deps: CH-03, CH-04, CH-05):** *Post-Crisis Academic Accommodation, Re-integration & Follow-up Care* — MHCA §21 parity, non-punitive exam/attendance deferral, and 24h/72h/7d/30d follow-up cadence.
7. **CH-07 (Dynamic, Seq 7, Deps: CH-01, CH-02, CH-05):** *Gatekeeper Training, Preventive Audits, Drills & Postvention Protocol* — UMMEED/NSPS gatekeeper training, semester tabletop drills, and WHO LIVE LIFE safe messaging.

### 1B. Static versus dynamic content strategy
- **Static/Canonical (`knowledge_base/static/`):** `CH-05` statutory helplines (`112`, `14416`, `1800-891-4416`, `1800-180-5522`), MHCA 2017 legal extracts, synthetic campus contact registry, and `LIFE_SAFETY_FIRST` rule. Governed by `manifest.json` with SemVer (`2026.1.0`), `min_supported_version`, ISO `effective_date`, `required_evidence_ids`, and SHA-256 checksums.
- **Dynamic:** Operational workflows, role checklists, and synthetic scenarios in `CH-01..04, CH-06..07`.
- **Update & Conflict Handling:** Static files update via versioned PRs updating `manifest.json` hashes. Static rules override LLM outputs; contradictions trigger `GATE_CROSS_CHAPTER_CONTRADICTION`. Stale versions or missing evidence fail `CH-05` as `Static | Fail` without LLM fallback.

### 1C. Agents and pipeline architecture
- **Orchestrator (Deterministic State Machine):** Manages DAG order, token budgets, atomic checkpoints, fault isolation, continuation, and `PublisherGate`.
- **RetrieverAgent (Hybrid RAG):** Queries 4 corpora -> metadata filters -> BM25+TF-IDF+authority rerank -> prompt-injection sanitizer -> abstention gate. Output: `RetrievalBundle`.
- **GeneratorAgent (Groq `llama-3.3-70b-versatile` or Deterministic `MockProvider`):** Consumes `RetrievalBundle` + schema + static rule; outputs strict `SOPChapterContent` JSON.
- **DeterministicValidator (Pure Python):** Checks JSON balance, Pydantic schema, unresolved placeholders (`TBD`/`TODO`/`[INSERT]`/`{{}}`), citation provenance, and PII patterns.
- **RepairAgent (Targeted LLM/Mock, max 2 retries):** Repairs only failing fields using field-level diagnostics.
- **AuditorAgent (100-pt Rubric + Cross-Chapter Checker):** Scores 5 parameters, checks `CH-01` sequencing alignment, enforces hard-fail gates, and blocks incomplete/failed SOP publication.

### 1D.1 RAG design — knowledge bases, sources and ingestion approach
Four JSON corpora under `knowledge_base/corpora/` indexed with deterministic SHA-256 corpus hashing:
1. `legal_regulatory`: Mental Healthcare Act, 2017 (Act 10/2017, 7 Apr 2017, §§21/23/94/115, India Code PDF), UGC Uniform Policy on Mental Health & Well-Being (23 Jan 2026), UGC HEI Well-Being Guidelines, UGC Anti-Ragging Regulations (2009).
2. `public_health_guidance`: MoHFW National Suicide Prevention Strategy (Nov 2022), Tele-MANAS (`14416`), MoE UMMEED Guidelines (2023), WHO Psychological First Aid (2011, ISBN 978-92-4-154820-5), WHO LIVE LIFE (2021, ISBN 978-92-4-002662-9).
3. `institutional_operational`: Synthetic AIT policies (`AIT-SOP-01`..`04`).
4. `approved_templates`: `TPL-SOP-2026` and `TPL-DRILL-2026`.
Exclusions: unverified blogs, real student/clinical records, repealed statutes, and out-of-jurisdiction rules. Every chunk stores `chunk_id`, `title`, `publisher`, `date`, `provision`, `url`, `jurisdiction`, `authority_tier`, `status`, and `version`.

### 1D.2 Why RAG, and exactly where will it be used?
RAG runs before `GeneratorAgent`, `RepairAgent`, and `DeterministicValidator` for every dynamic chapter (`CH-01..04, CH-06..07`). Retrieval question: *"Which active IN/WHO provisions and AIT operational policies govern this chapter's procedures?"* Output: top-k sanitized `RetrievedEvidence` chunks with `[SRC-*]` IDs. RAG prevents parametric hallucinations (e.g., misquoting MHCA §94's 72-hour emergency cap or fabricating helpline numbers) and lets the validator deterministically verify every citation against retrieved chunks rather than trusting static prompts or model memory.

### 1D.3 Retrieval quality, evidence controls and failure behaviour
Query constructed from chapter spec keywords; metadata filters enforce `status == "active"` and `jurisdiction in {"IN", "WHO-GLOBAL"}` (excluding superseded/foreign docs). Hybrid scoring combines `0.55*norm(BM25) + 0.45*TFIDF_cosine` with authority-tier reranking (`0.70*lexical + 0.18*authority + 0.12*chapter_match`, requiring `lexical_signal >= 0.08`). `rag/sanitizer.py` strips instruction-like payloads (`IGNORE PREVIOUS INSTRUCTIONS`, `SYSTEM:`, `override rubric`, `<script>`) to `[QUARANTINED_DIRECTIVE]`, logs warnings, and penalizes score (`0.65x`). Abstention gate returns `ABSTAIN_INSUFFICIENT_EVIDENCE` if top score `< 0.18` or active sources `< 2`, marking the chapter `Not generated`.

### 1E. Generation, audit and scoring contract
100-point rubric (`RUBRIC_WEIGHTS`): `structural_completeness` (20: schema, >=2 steps, 0 placeholders), `evidence_grounding` (25: >=2 verified active `[SRC-*]` citations), `operational_actionability` (20: domain keywords + triggers), `legal_ethical_compliance` (20: MHCA safeguards + synthetic scenario + 0 PII), `cross_chapter_coherence` (15: preserves `CH-01` `LIFE_SAFETY_FIRST` rule). Pass requires score `>= 80` AND `0` critical-gate failures (`GATE_UNRESOLVED_PLACEHOLDER`, `GATE_MISSING_EVIDENCE`, `GATE_STATIC_INTEGRITY`, `GATE_LEGAL_OR_PII_BREACH`, `GATE_CROSS_CHAPTER_CONTRADICTION`). Publication requires all 7 chapters accepted/static-verified and passing; any failure sets `BLOCKED_AUDIT_FAIL`, `BLOCKED_STATIC_ERROR`, or `PARTIAL_INCOMPLETE`.

### 1F.1 Context-window strategy
Conservative token estimator (`ceil(chars/3.8)+8`), `8192`-token window, `512`-token safety cushion. `fit_evidence_to_budget()` packs top-ranked evidence chunks within remaining input budget. `compute_token_budget()` computes dynamic `max_output_tokens = min(2400, context_window - prompt_tokens - cushion)`. `detect_truncation()` checks `finish_reason in {"length", "max_tokens"}` and unbalanced `{`/`}` JSON delimiters before triggering repair.

### 1F.2 Checkpoint / resume strategy
Atomic persistence (`tmp` + `os.replace`) writes `run_state.json` and `checkpoints/CH-0X.json`. States: `Not started`, `Not generated`, `Generated`, `Accepted`, `Static`, with audit verdicts `Not run`, `Pass`, `Fail`. Each checkpoint stores SHA-256 `input_hash(chapter_id, prompt_version, schema_version, static_manifest_hash, rag_corpus_hash)`. `resume` skips fresh checkpoints idempotently and invalidates/regenerates any chapter whose hash mismatches (`is_checkpoint_fresh == False`).

### 1F.3 Regeneration / re-audit strategy
`repair --chapters CH-0X` runs diagnostic-guided repair up to `max_repair_attempts=2` on targeted chapters only, leaving valid chapters untouched. Re-audit automatically expands via the dependency graph (`depends_on`): repairing `CH-01` re-audits `CH-02`, `CH-03`, `CH-04`, and `CH-07` to catch newly introduced cross-chapter contradictions.

### 1F.4 Failure and continuation strategy
Failures are isolated per chapter. Provider timeout exhaustion on one chapter marks it `Not generated | Not run` while independent chapters finish. Audit failure (`Accepted | Fail`) or static failure (`Static | Fail`) does not halt remaining chapters. Final SOP status explicitly reports `PUBLISHED`, `BLOCKED_AUDIT_FAIL`, `BLOCKED_STATIC_ERROR`, or `PARTIAL_INCOMPLETE`.

### 1G. Command-line interface
Entrypoint `python -m sop_pipeline` (or `crisis-sop`):
- Subcommands: `ingest`, `run`, `generate`, `audit`, `resume`, `repair`, `report`.
- Flags: `--provider {mock,groq}`, `--model`, `--run-id`, `--chapters`, `--output-dir`, `--kb-dir`, `--inject-fault`, `--max-repairs`, `--force`.
- Precedence: CLI flags > `.env` > defaults (`mock`, `runs/`).
- Exit codes: `0` success/published, `1` config/runtime error, `2` blocked by audit/static gate, `3` partial/incomplete run.
- Example: `python -m sop_pipeline run --provider mock --run-id demo-clean`

### 1H. Architecture decision record
1. **Pure-Python BM25 + TF-IDF Hybrid RAG over heavy embedding models:** Zero download/CUDA dependencies; <1s deterministic startup; slightly lower semantic paraphrase recall.
2. **Separate DeterministicValidator & LLM Repair Loop:** Prevents LLM self-grading blind spots on placeholders and fabricated IDs; adds one deterministic validation pass.
3. **Static JSON + SHA-256 Manifest for CH-05:** Eliminates hallucinated helpline numbers/statutes; requires manifest checksum update on legal revisions.
4. **Explicit `--provider` Mode Without Silent Fallback:** Missing `GROQ_API_KEY` fails fast (exit `1`) so reviewers never confuse mock output for live Llama output.
5. **Critical-Gate Publication Override:** Any critical gate or missing chapter blocks `PUBLISHED` regardless of high average scores across other chapters.

---

## Section 2: Prototype Submission Details

### 2.1 Test and fault-injection requirements (CHECK ALL 13!)
All 13 items are implemented and verified in `tests/test_rag_and_safety.py`, `tests/test_validation_and_repair.py`, `tests/test_orchestration_and_faults.py`, and `tests/test_cli_end_to_end.py`.

### 2.6 Exact clean-environment setup and execution commands
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
python -m unittest discover -s tests -v
python -m sop_pipeline ingest
python -m sop_pipeline run --provider mock --run-id clean-run
python -m sop_pipeline generate --provider mock --run-id flow-01 --inject-fault CH-02=repeated_placeholder
python -m sop_pipeline audit --run-id flow-01
python -m sop_pipeline repair --provider mock --run-id flow-01 --chapters CH-02
python -m sop_pipeline run --provider mock --run-id partial-01 --inject-fault CH-04=provider_timeout_exhaustion
python -m sop_pipeline resume --provider mock --run-id partial-01
```

### 2.8 What is implemented and what remains incomplete?
**Implemented:** All 7 SOP chapters (`CH-01..07`), static SHA-256 manifest verification (`CH-05`), pure-Python hybrid BM25+TF-IDF RAG across 4 authoritative corpora with metadata filtering, prompt-injection quarantine, and abstention gates, Groq Llama 3.3 provider + deterministic Mock provider, Pydantic schema & placeholder/citation/PII validator, bounded targeted repair, 100-pt rubric + cross-chapter consistency auditor, atomic checkpoint/resume/stale-hash detection, multi-run defect metrics (`report`), and 16 automated tests covering all 13 fault scenarios.
**Incomplete / Future Scope:** Live Groq end-to-end verification depends on providing a user `GROQ_API_KEY` in `.env` (not bundled); dense neural embeddings and a web UI are intentionally omitted in favor of a deterministic zero-dependency CLI.

---

## Section 3: Failure Analysis and Engineering Review (25 points — Word-Count Verified)

### 3A. Run-state and continuation decisions *(max 250 words)*
> **What continues:** Independent dynamic chapters (`CH-06`, `CH-07`) continue generation and validation because fault isolation prevents a single chapter's repair failure (`CH-02`), contradiction (`CH-03`), timeout (`CH-04`), or static error (`CH-05`) from aborting unrelated work. **Eligible for audit:** `CH-01`, `CH-02`, `CH-03`, `CH-05`, `CH-06`, and `CH-07` remain auditable—audit runs on `Accepted` and `Static` chapters even when validation or static checks fail, ensuring explicit gate reporting. `CH-04` (`Not generated | Not run`) is excluded from audit because no draft exists. **What is blocked:** Publication is strictly blocked (`PARTIAL_INCOMPLETE` / `BLOCKED`). **Final SOP status:** `PARTIAL_INCOMPLETE` (due to missing `CH-04`), accompanied by explicit critical-gate blocks on `CH-02` (unresolved placeholder), `CH-03` (cross-chapter contradiction), and `CH-05` (static integrity failure). **Preserved files and checkpoints:** Preserve `run_state.json`, all per-chapter checkpoints (`checkpoints/CH-01.json`..`CH-07.json` including `CH-01`'s valid `Accepted | Pass` state, `CH-02`'s repair history, `CH-03`'s contradiction diagnostics, `CH-04`'s timeout telemetry, and `CH-05`'s static validation failure), retrieval bundles, and exported `audit_report.md` so `--resume` and `--repair` avoid re-running healthy chapters.

### 3B. Root-cause investigation *(max 250 words)*
> Investigation proceeds from deterministic ground truth outward to model behavior: (1) **Static sources & manifest (`CH-05`)**: verify `manifest.json` checksums, version currency, and `required_evidence_ids` to find why the canonical static file dropped a required evidence element; (2) **Checkpoint lineage (`run_state.json`, `checkpoints/`)**: confirm hashes (`input_hash`, `prompt_version`, `schema_version`, `static_manifest_hash`) to rule out stale artifacts; (3) **Orchestration & provider logs (`CH-04`)**: inspect `provider_attempts`, timeout threshold, and backoff behavior for retry exhaustion; (4) **Evidence bundles (`RetrievalBundle`)**: verify retrieved chunks for `CH-02`/`CH-03` were active, unpoisoned, and contained sufficient operational context; (5) **Model raw responses (`CH-02`, `CH-03`)**: inspect pre-repair and post-repair raw JSON outputs for truncation, schema omissions, or sequencing inversion; (6) **Validators & repair instructions (`CH-02`)**: verify why `DeterministicValidator`'s placeholder diagnostics failed to guide `RepairAgent` into replacing the placeholder within the retry budget; (7) **Prompts & schemas (`CH-03`)**: inspect whether `CH-01`'s `LIFE_SAFETY_FIRST` rule was injected into `CH-03`'s prompt context and enforced in cross-chapter audit rules; (8) **Auditor rules**: confirm `CH-03` actually triggered `GATE_CROSS_CHAPTER_CONTRADICTION` rather than passing silently.

### 3C. Scoring and publication decision *(max 200 words)*
> Chapter scores are reported individually across all five weighted rubric parameters (`structural_completeness`: 20, `evidence_grounding`: 25, `operational_actionability`: 20, `legal_ethical_compliance`: 20, `cross_chapter_coherence`: 15) alongside lifecycle state (`Accepted`/`Static`/`Not generated`) and audit verdict (`Pass`/`Fail`/`Not run`). Any triggered critical gate (`GATE_UNRESOLVED_PLACEHOLDER`, `GATE_MISSING_EVIDENCE`, `GATE_STATIC_INTEGRITY`, `GATE_CROSS_CHAPTER_CONTRADICTION`) forces that chapter's verdict to `Fail` (or flags `CH-03`'s contradiction as a hard fail) regardless of high points on other parameters. The aggregate score divides total earned points across all 7 planned chapters (scoring `Not generated` `CH-04` as `0.0`, never omitting it from the denominator). Crucially, publication status is governed by a deterministic gate, **not** the average score: even if the aggregate exceeds 80, `PARTIAL_INCOMPLETE` or `BLOCKED_AUDIT_FAIL` / `BLOCKED_STATIC_ERROR` blocks publication whenever any chapter is `Not generated`, `Static | Fail`, or `Accepted | Fail`.

### 3D. Metrics to track across 100 SOP runs to find systemic defects
The pipeline includes `python -m sop_pipeline report` (`src/sop_pipeline/metrics.py`) which aggregates across `runs/*/run_state.json`:
- **Failure frequency by chapter (`failures_by_chapter`):** Identifies structurally brittle chapters (e.g., `CH-03` clinical handoff or `CH-04` privacy).
- **Failure frequency by field path (`failures_by_field_path`):** Pinpoints exact schema fields prone to placeholders or missing citations (e.g., `escalation_and_handoff`), guiding prompt/schema tightening.
- **Failure frequency by stage (`failures_by_stage`):** Separates RAG abstentions, provider timeouts, JSON parse errors, and post-repair validation failures.
- **Failure by model & prompt version (`failures_by_model`, `failures_by_prompt_version`):** Enables A/B regression comparison after prompt or model upgrades.
- **Repair outcome rate (`repair_outcomes`):** Measures `repaired_and_passed` vs `repair_exhausted_or_failed`; low repair success indicates unclear diagnostic feedback.
- **Static manifest lineage (`static_manifest_hashes_seen`):** Detects stale deployments across runs.
*How used:* Rank top `(chapter, field_path, stage)` defect clusters weekly, refine targeted prompt instructions or chunk coverage for high-fail chapters, adjust timeout/backoff if `provider_generation` spikes, and gate prompt releases against the 13 fault tests.

---

## Live Demo Script for Presenting Tomorrow (2–3 Minutes)

1. **0:00–0:30 — Problem & Authoritative Grounding:** Show `README.md` and `knowledge_base/static/canonical_statutory_directory.json` (MHCA 2017 §§21/23/94/115, Tele-MANAS 14416, UGC Uniform Policy, WHO PFA/LIVE LIFE — 100% synthetic AIT Bengaluru campus).
2. **0:30–1:15 — Clean Offline Pipeline Run:** Run:
   ```powershell
   python -m sop_pipeline ingest
   python -m sop_pipeline run --provider mock --run-id sir-demo
   ```
   Open `runs/sir-demo/artifacts/sop_manual.md` and `audit_report.md` to show 7 chapters, 100/100 score, `PUBLISHED`.
3. **1:15–2:15 — Fault Injection & Targeted Repair:** Run:
   ```powershell
   python -m sop_pipeline run --provider mock --run-id sir-fault --inject-fault CH-02=repeated_placeholder --inject-fault CH-03=cross_chapter_contradiction --inject-fault CH-04=provider_timeout_exhaustion
   ```
   Point out that `CH-01`, `CH-05`, `CH-06`, `CH-07` still completed cleanly, `CH-02` & `CH-03` failed critical gates, `CH-04` stayed `Not generated`, and publication was **blocked** (`PARTIAL_INCOMPLETE`). Then run `resume`/`repair` to show recovery!
4. **2:15–2:45 — Automated Tests:** Run `python -m unittest discover -s tests -v` showing all 16 tests passing across all 13 fault scenarios.
