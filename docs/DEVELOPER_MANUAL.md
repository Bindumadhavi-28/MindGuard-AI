# Developer Manual — Mental Wellness Crisis Response SOP Pipeline

## 1. Repository Layout

- `src/sop_pipeline/config.py`: `ChapterSpec` registry (`CH-01`..`CH-07`), `RUBRIC_WEIGHTS`, prompt/schema versions, and `PipelineConfig`.
- `src/sop_pipeline/models.py`: Strict Pydantic v2 models (`EvidenceChunk`, `RetrievalBundle`, `SOPChapterContent`, `ValidationResult`, `AuditReport`, `ChapterCheckpoint`, `RunState`).
- `src/sop_pipeline/tokens.py`: Conservative token estimation, evidence packing (`fit_evidence_to_budget`), dynamic output capping, and truncation detection.
- `src/sop_pipeline/sources.py`: `load_static_canonical_chapter()` verifying `manifest.json` SHA-256 digests, SemVer floor, and required evidence IDs.
- `src/sop_pipeline/rag/`:
  - `index.py`: Loads 4 JSON corpora and computes deterministic SHA-256 corpus digest.
  - `sanitizer.py`: Regex quarantine for instruction-like/malicious payloads in retrieved docs.
  - `retriever.py`: Hybrid BM25 + TF-IDF cosine scorer, metadata filter, authority-tier reranker, and abstention gate.
- `src/sop_pipeline/providers/`: `LLMProvider` ABC, `GroqProvider` (exponential backoff + JSON mode), `MockProvider` (deterministic + fault hooks).
- `src/sop_pipeline/agents/`: `GeneratorAgent`, `DeterministicValidator`, `RepairAgent`, `AuditorAgent`.
- `src/sop_pipeline/checkpoint.py`: Atomic temp-file + `os.replace` checkpoint persistence and SHA-256 stale-checkpoint detection.
- `src/sop_pipeline/orchestrator.py`: State machine coordinating static load, RAG, generation, repair, audit, dependency re-audit, and publication gate.
- `src/sop_pipeline/metrics.py`: Multi-run defect telemetry aggregator.
- `src/sop_pipeline/exporter.py`: Renders `sop_manual.md`, `audit_report.md`, and `sop_bundle.json`.

## 2. Extending the Pipeline

### Adding a New Dynamic Chapter
1. Append a `ChapterSpec` entry in `src/sop_pipeline/config.py` (`CHAPTER_SPECS`) with unique `chapter_id`, `depends_on`, `corpora`, `retrieval_query`, and `required_keywords`.
2. Add corresponding deterministic blueprint in `src/sop_pipeline/providers/mock_provider.py` (`_MOCK_CHAPTER_BLUEPRINTS`).
3. Ensure relevant authoritative chunks in `knowledge_base/corpora/` list the new chapter ID in `chapters`.

### Adding a New LLM Provider
1. Subclass `LLMProvider` in `src/sop_pipeline/providers/` implementing `complete_json(...) -> ProviderResponse`.
2. Register the provider key in `create_provider()` inside `src/sop_pipeline/orchestrator.py` and in `cli.py` `--provider` choices.

### Updating Static Canonical Sources (`CH-05`)
1. Update `knowledge_base/static/canonical_statutory_directory.json` or `synthetic_campus_registry.json`.
2. Recompute SHA-256 digests and update `manifest_version` + `files.*.sha256` inside `knowledge_base/static/manifest.json`.
3. Verify via `python -m sop_pipeline ingest`. Any mismatch immediately triggers `STATIC_CHECKSUM_MISMATCH`.

## 3. Running the Test Suite

```powershell
python -m unittest discover -s tests -v
```
Tests are written using `unittest.TestCase` and are also compatible with `pytest -v`. Every test uses `tempfile.TemporaryDirectory()` so test artifacts never pollute the repository.
