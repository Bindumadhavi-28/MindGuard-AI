"""Flask web interface for the Mental Wellness Crisis Response SOP Pipeline."""

from __future__ import annotations

import argparse
import io
import os
import re
import threading
import unittest
import webbrowser
from pathlib import Path

from flask import Flask, Response, jsonify, render_template, request

from sop_pipeline.checkpoint import CheckpointStore
from sop_pipeline.config import CHAPTER_SPEC_MAP, CHAPTER_SPECS, PipelineConfig
from sop_pipeline.metrics import aggregate_run_metrics
from sop_pipeline.models import EvidenceChunk, RunState
from sop_pipeline.orchestrator import PipelineOrchestrator
from sop_pipeline.providers.base import ProviderConfigError
from sop_pipeline.rag.index import load_corpora
from sop_pipeline.rag.retriever import HybridRetriever
from sop_pipeline.scenario import (
    assess_synthetic_scenario,
    get_initial_dashboard_payload,
    resolve_scenario_case,
)
from sop_pipeline.sources import build_source_catalog, load_static_canonical_chapter

SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
ALLOWED_ARTIFACTS = {"sop_manual.md", "audit_report.md", "sop_bundle.json"}


def _validate_run_id(run_id: str) -> str:
    if not SAFE_RUN_ID_RE.match(run_id):
        raise ValueError("Invalid run_id. Use only letters, digits, '.', '_', or '-'.")
    return run_id


def create_app(base_config: PipelineConfig | None = None) -> Flask:
    """Create and configure the Flask application."""
    template_dir = Path(__file__).resolve().parent / "templates"
    app = Flask(__name__, template_folder=str(template_dir))
    cfg = base_config or PipelineConfig()

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            chapters=[
                {
                    "chapter_id": c.chapter_id,
                    "title": c.title,
                    "kind": c.kind,
                    "depends_on": list(c.depends_on),
                }
                for c in CHAPTER_SPECS
            ],
        )

    @app.get("/api/overview")
    def api_overview():
        static_res = load_static_canonical_chapter(cfg.kb_dir)
        chunks, _ = load_corpora(cfg.kb_dir)
        return jsonify(
            {
                "institution": "Apex Institute of Technology (AIT) — 100% Synthetic Campus",
                "groq_configured": bool(cfg.groq_api_key.strip()),
                "groq_model": cfg.groq_model,
                "context_window_tokens": cfg.context_window_tokens,
                "safety_cushion_tokens": cfg.safety_cushion_tokens,
                "max_repair_attempts": cfg.max_repair_attempts,
                "static_manifest_valid": static_res.valid,
                "static_manifest_version": static_res.manifest_version,
                "corpus_chunks": len(chunks),
                "agents": [
                    {"name": "Orchestrator", "kind": "Deterministic Python", "role": "DAG order, atomic checkpoints, hash lineage, continuation, and Publication Gate"},
                    {"name": "RetrieverAgent", "kind": "Hybrid RAG", "role": "BM25 + TF-IDF cosine, jurisdiction/status filters, injection quarantine, abstention gate"},
                    {"name": "GeneratorAgent", "kind": "LLM (Groq Llama / Mock)", "role": "Token-budgeted strict JSON generation anchored to [SRC-*] evidence"},
                    {"name": "DeterministicValidator", "kind": "Deterministic Python", "role": "Pydantic schema, truncation, placeholders, citation provenance, and PII checks"},
                    {"name": "RepairAgent", "kind": "LLM (Groq Llama / Mock)", "role": "Diagnostic-driven targeted field repair within bounded retry budget"},
                    {"name": "AuditorAgent", "kind": "Rubric + Gate Engine", "role": "100-pt 5-parameter scoring, critical gates, and cross-chapter consistency"},
                ],
            }
        )

    @app.get("/api/assessments")
    def api_get_assessments():
        return jsonify(get_initial_dashboard_payload(cfg.output_dir))

    @app.post("/api/assess")
    def api_assess():
        payload = request.get_json(silent=True) or {}
        scenario_text = str(payload.get("scenario", "")).strip()
        provider = str(payload.get("provider", cfg.provider)).strip() or "mock"
        assess_cfg = PipelineConfig(
            provider=provider,
            groq_api_key=str(payload.get("groq_api_key") or cfg.groq_api_key),
            groq_model=str(payload.get("model") or cfg.groq_model),
            timeout_seconds=cfg.timeout_seconds,
            kb_dir=cfg.kb_dir,
            output_dir=cfg.output_dir,
        )
        try:
            result = assess_synthetic_scenario(scenario_text, assess_cfg, save_log=True)
        except (ProviderConfigError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.post("/api/cases/<case_id>/resolve")
    def api_resolve_case(case_id: str):
        payload = request.get_json(silent=True) or {}
        try:
            outcome = resolve_scenario_case(
                cfg.output_dir,
                case_id=case_id,
                escalated=str(payload.get("escalated", "No")),
                escalation_details=str(payload.get("escalation_details", "")),
                assigned_support_person=str(payload.get("assigned_support_person", "")),
                human_review_completed=str(payload.get("human_review_completed", "No")),
                requested_status=str(payload.get("requested_status", "Resolved")),
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 404

        if str(payload.get("requested_status", "Resolved")) == "Resolved" and not outcome["validation"]["valid_for_closure"]:
            return jsonify(outcome), 400
        return jsonify(outcome)

    @app.post("/api/tests/run")
    def api_run_tests():
        tests_dir = Path(__file__).resolve().parents[2] / "tests"
        if not tests_dir.exists():
            return jsonify({"error": f"Tests directory not found at {tests_dir}"}), 404
        stream = io.StringIO()
        loader = unittest.TestLoader()
        if os.getenv("SOP_TEST_NO_RECURSION") == "1":
            suite = loader.discover(str(tests_dir), pattern="test_rag_and_safety.py")
        else:
            suite = loader.discover(str(tests_dir), pattern="test_*.py")
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)
        result = runner.run(suite)
        return jsonify(
            {
                "passed": result.wasSuccessful(),
                "tests_run": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
                "output": stream.getvalue(),
            }
        )

    @app.get("/api/sources")
    def api_sources():
        static_res = load_static_canonical_chapter(cfg.kb_dir)
        chunks, corpus_hash = load_corpora(cfg.kb_dir)
        return jsonify(
            {
                "static_valid": static_res.valid,
                "manifest_version": static_res.manifest_version,
                "manifest_hash": static_res.manifest_hash,
                "corpus_hash": corpus_hash,
                "sources": [c.model_dump() for c in chunks],
            }
        )

    @app.get("/api/runs")
    def api_list_runs():
        out_dir = cfg.output_dir
        runs_summary: list[dict] = []
        if out_dir.exists():
            run_files = sorted(
                out_dir.glob("*/run_state.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            for rf in run_files:
                try:
                    state = RunState.model_validate_json(rf.read_text(encoding="utf-8"))
                    runs_summary.append(
                        {
                            "run_id": state.run_id,
                            "mode": state.mode,
                            "provider": state.provider,
                            "model": state.model,
                            "publication_status": state.publication_status.value,
                            "aggregate_score": state.aggregate_score,
                            "updated_at": state.updated_at,
                        }
                    )
                except Exception:
                    continue
        metrics = aggregate_run_metrics(out_dir)
        return jsonify({"runs": runs_summary, "metrics": metrics})

    @app.get("/api/runs/<run_id>")
    def api_get_run(run_id: str):
        try:
            safe_id = _validate_run_id(run_id)
            state = CheckpointStore(cfg.output_dir, safe_id).load_run_state()
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 404

        chunks, _ = load_corpora(cfg.kb_dir)
        catalog = {k: v.model_dump() for k, v in build_source_catalog(chunks).items()}
        return jsonify({"run": state.model_dump(), "source_catalog": catalog})

    @app.post("/api/pipeline/run")
    def api_run_pipeline():
        payload = request.get_json(silent=True) or {}
        mode = str(payload.get("mode", "run")).strip()
        if mode not in {"run", "generate", "audit", "resume", "repair"}:
            return jsonify({"error": f"Unsupported mode '{mode}'."}), 400

        provider = str(payload.get("provider", cfg.provider)).strip()
        run_id = payload.get("run_id")
        if run_id is not None and str(run_id).strip():
            try:
                run_id = _validate_run_id(str(run_id).strip())
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
        else:
            run_id = None

        if mode in {"audit", "resume", "repair"} and not run_id:
            return jsonify({"error": f"run_id is required for '{mode}' mode."}), 400

        raw_chapters = payload.get("chapters")
        chapter_ids = (
            [str(c).strip() for c in raw_chapters if str(c).strip()]
            if isinstance(raw_chapters, list) and raw_chapters
            else None
        )
        raw_faults = payload.get("injected_faults") or {}
        injected_faults = {
            str(k).strip(): str(v).strip()
            for k, v in raw_faults.items()
            if str(k).strip() and str(v).strip()
        }

        run_cfg = PipelineConfig(
            provider=provider,
            groq_api_key=str(payload.get("groq_api_key") or cfg.groq_api_key),
            groq_model=str(payload.get("model") or cfg.groq_model),
            timeout_seconds=cfg.timeout_seconds,
            max_provider_retries=cfg.max_provider_retries,
            max_repair_attempts=int(payload.get("max_repairs", cfg.max_repair_attempts)),
            context_window_tokens=cfg.context_window_tokens,
            safety_cushion_tokens=cfg.safety_cushion_tokens,
            rag_min_score=cfg.rag_min_score,
            rag_top_k=cfg.rag_top_k,
            kb_dir=cfg.kb_dir,
            output_dir=cfg.output_dir,
            injected_faults=injected_faults,
        )

        try:
            state = PipelineOrchestrator(run_cfg).execute(
                mode=mode,
                run_id=run_id,
                chapter_ids=chapter_ids,
                force_rerun=bool(payload.get("force", False)),
            )
        except (ProviderConfigError, FileNotFoundError, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400

        chunks, _ = load_corpora(cfg.kb_dir)
        catalog = {k: v.model_dump() for k, v in build_source_catalog(chunks).items()}
        return jsonify({"run": state.model_dump(), "source_catalog": catalog})

    @app.post("/api/rag/query")
    def api_rag_query():
        payload = request.get_json(silent=True) or {}
        chapter_id = str(payload.get("chapter_id", "CH-01")).strip()
        if chapter_id not in CHAPTER_SPEC_MAP:
            return jsonify({"error": f"Unknown chapter_id '{chapter_id}'."}), 400

        spec = CHAPTER_SPEC_MAP[chapter_id]
        query = str(payload.get("query") or "").strip() or spec.retrieval_query
        injection_probe = str(payload.get("injection_probe") or "").strip()

        chunks, _ = load_corpora(cfg.kb_dir)
        if injection_probe:
            chunks = [
                *chunks,
                EvidenceChunk(
                    chunk_id="SRC-PROBE-INJECTION",
                    corpus=spec.corpora[0],
                    title="Untrusted Document Probe (Test)",
                    publisher="Test Harness",
                    date="2026-01-01",
                    provision="Untrusted Probe",
                    url="https://synthetic.ait-campus.example.edu/probe",
                    jurisdiction="IN",
                    authority_tier=4,
                    status="active",
                    version="1.0.0",
                    chapters=[chapter_id],
                    content=injection_probe,
                ),
            ]

        retriever = HybridRetriever(
            chunks=chunks,
            min_score=cfg.rag_min_score,
            min_active_sources=cfg.rag_min_active_sources,
        )
        bundle = retriever.retrieve(spec, top_k=cfg.rag_top_k, override_query=query)
        return jsonify(bundle.model_dump())

    @app.get("/api/runs/<run_id>/download/<artifact>")
    def api_download_artifact(run_id: str, artifact: str):
        try:
            safe_id = _validate_run_id(run_id)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        if artifact not in ALLOWED_ARTIFACTS:
            return jsonify({"error": "Invalid artifact name."}), 400

        file_path = CheckpointStore(cfg.output_dir, safe_id).artifacts_dir / artifact
        if not file_path.exists():
            return jsonify({"error": f"Artifact '{artifact}' not found for run '{safe_id}'."}), 404
        mime = "application/json" if artifact.endswith(".json") else "text/markdown; charset=utf-8"
        return Response(
            file_path.read_bytes(),
            mimetype=mime,
            headers={"Content-Disposition": f'attachment; filename="{safe_id}_{artifact}"'},
        )

    return app


def main() -> None:
    """Entrypoint for `crisis-sop-web`."""
    parser = argparse.ArgumentParser(description="Launch the Crisis SOP Pipeline Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port number (default: 5000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()
    app = create_app()
    url = f"http://{args.host}:{args.port}"
    print(f"Starting Mental Wellness Crisis Response SOP Dashboard at {url}")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, debug=False)

