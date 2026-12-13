# Operator Manual — Mental Wellness Crisis Response SOP Pipeline

## 1. Prerequisites & Clean Setup

- Python `>=3.10` (tested on Python `3.13.1`)
- No API keys required for **Deterministic Mock Mode** (`--provider mock`).
- Optional `GROQ_API_KEY` from Groq Console for live **Llama 3.3 70B** execution (`--provider groq`).

### Setup Commands (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
Copy-Item .env.example .env
```

## 2. Verifying Knowledge Base & Static Manifest

Before running the pipeline, verify SHA-256 static checksums and load all 4 RAG corpora:
```powershell
python -m sop_pipeline ingest
```
Expected output:
```text
Static Manifest Valid: True (version=2026.1.0, sha256=...)
RAG Corpus Chunks: 18 (corpus_sha256=...)
```

## 3. Standard Execution Modes

### A. Full Offline Mock Run (Generate + Audit + Export)
```powershell
python -m sop_pipeline run --provider mock --run-id demo-clean
```
Outputs generated under `runs/demo-clean/`:
- `run_state.json` — Complete run status, publication verdict, aggregate score
- `checkpoints/CH-01.json` ... `CH-07.json` — Atomic per-chapter checkpoints with SHA-256 lineage
- `artifacts/sop_manual.md` — Formatted 7-chapter Crisis Response SOP + Verified Bibliography
- `artifacts/audit_report.md` — Parameter-level scoring & critical-gate report
- `artifacts/sop_bundle.json` — Machine-readable JSON bundle

### B. Live Groq / Llama Execution
Set `GROQ_API_KEY` in `.env`, then run:
```powershell
python -m sop_pipeline run --provider groq --model llama-3.3-70b-versatile --run-id groq-run-01
```

### C. Generation-Only, Audit-Only, Resume, and Targeted Repair
```powershell
# 1. Generate drafts without running audit
python -m sop_pipeline generate --provider mock --run-id workflow-01 --inject-fault CH-02=repeated_placeholder

# 2. Audit the generated run (exits with code 2: BLOCKED_AUDIT_FAIL)
python -m sop_pipeline audit --run-id workflow-01

# 3. Targeted repair of CH-02 only + automatic re-audit (exits with code 0: PUBLISHED)
python -m sop_pipeline repair --provider mock --run-id workflow-01 --chapters CH-02

# 4. Simulate interrupted/partial run (CH-04 timeout), then resume cleanly
python -m sop_pipeline run --provider mock --run-id partial-01 --inject-fault CH-04=provider_timeout_exhaustion
python -m sop_pipeline resume --provider mock --run-id partial-01

# 5. Aggregate defect metrics across all runs
python -m sop_pipeline report
```

## 4. Fault-Injection Demo Commands

| Scenario | Command Flag |
|---|---|
| Malformed/truncated JSON (auto-repaired) | `--inject-fault CH-01=malformed_truncated_json` |
| Repeated placeholder after repair | `--inject-fault CH-02=repeated_placeholder` |
| Unsupported claim / missing citation | `--inject-fault CH-04=missing_evidence` |
| RAG low-confidence abstention | `--inject-fault CH-01=rag_low_confidence` |
| Static missing evidence / stale version | `--inject-fault CH-05=static_missing_evidence` |
| Provider timeout exhaustion | `--inject-fault CH-04=provider_timeout_exhaustion` |
| Cross-chapter contradiction (CH-03 vs CH-01) | `--inject-fault CH-03=cross_chapter_contradiction` |

## 5. Exit Code Reference

- `0`: Pipeline succeeded (`PUBLISHED` or `GENERATION_ONLY`)
- `1`: Configuration/CLI error (e.g., missing `GROQ_API_KEY` or missing `--run-id`)
- `2`: Blocked by Audit Gate or Static Integrity Error (`BLOCKED_AUDIT_FAIL` / `BLOCKED_STATIC_ERROR`)
- `3`: Partial / Incomplete Run (`PARTIAL_INCOMPLETE`)
