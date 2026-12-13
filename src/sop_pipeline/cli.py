"""Command-line interface for the Mental Wellness Crisis Response SOP Pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sop_pipeline.config import CHAPTER_SPECS, PipelineConfig
from sop_pipeline.metrics import aggregate_run_metrics
from sop_pipeline.models import PublicationStatus, RunState
from sop_pipeline.orchestrator import PipelineOrchestrator
from sop_pipeline.providers.base import ProviderConfigError
from sop_pipeline.rag.index import load_corpora
from sop_pipeline.sources import load_static_canonical_chapter


def _parse_faults(items: list[str] | None) -> dict[str, str]:
    """Parse `--inject-fault CH-02=repeated_placeholder` pairs."""
    faults: dict[str, str] = {}
    if not items:
        return faults
    for item in items:
        if "=" in item:
            ch, fault = item.split("=", 1)
            faults[ch.strip()] = fault.strip()
        else:
            faults["*"] = item.strip()
    return faults


def _exit_code_for_state(state: RunState) -> int:
    if state.publication_status in {PublicationStatus.PUBLISHED, PublicationStatus.GENERATION_ONLY}:
        return 0
    if state.publication_status == PublicationStatus.PARTIAL_INCOMPLETE:
        return 3
    if state.publication_status in {
        PublicationStatus.BLOCKED_AUDIT_FAIL,
        PublicationStatus.BLOCKED_STATIC_ERROR,
    }:
        return 2
    return 1


def _print_summary(state: RunState, output_dir: Path) -> None:
    print(f"\n=== Mental Wellness Crisis Response SOP Pipeline ({state.run_id}) ===")
    print(f"Mode: {state.mode} | Provider: {state.provider} ({state.model})")
    print(f"Publication Status: {state.publication_status.value} | Aggregate Score: {state.aggregate_score}/100")
    print(f"Artifacts: {output_dir / state.run_id / 'artifacts'}")
    print("-" * 86)
    print(f"{'Chapter':<8} {'State':<15} {'Verdict':<10} {'Score':>7}  {'Notes / Gates'}")
    print("-" * 86)
    for spec in CHAPTER_SPECS:
        cp = state.chapters.get(spec.chapter_id)
        if cp is None:
            print(f"{spec.chapter_id:<8} {'Not started':<15} {'Not run':<10} {'0.0':>7}  -")
            continue
        score = f"{cp.audit_report.total_score:.1f}" if cp.audit_report else "0.0"
        notes = ""
        if cp.audit_report and cp.audit_report.critical_gate_failures:
            notes = "; ".join(cp.audit_report.critical_gate_failures)
        elif cp.error_message:
            notes = cp.error_message
        else:
            notes = "OK"
        print(f"{spec.chapter_id:<8} {cp.lifecycle_state.value:<15} {cp.audit_verdict.value:<10} {score:>7}  {notes[:64]}")
    print("-" * 86)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="crisis-sop",
        description="Mental Wellness Crisis Response SOP Pipeline CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--provider", choices=["mock", "groq"], default=None, help="LLM provider (default: env SOP_PROVIDER or mock)")
        p.add_argument("--model", default=None, help="Override Groq/Mock model name")
        p.add_argument("--output-dir", type=Path, default=None, help="Output runs directory (default: runs)")
        p.add_argument("--kb-dir", type=Path, default=None, help="Knowledge base directory")
        p.add_argument("--run-id", default=None, help="Explicit run identifier")
        p.add_argument("--chapters", default=None, help="Comma-separated chapter IDs (e.g. CH-01,CH-02)")
        p.add_argument("--inject-fault", action="append", default=None, help="Fault injection hook: CH-02=repeated_placeholder")
        p.add_argument("--max-repairs", type=int, default=None, help="Override max repair attempts")

    p_run = sub.add_parser("run", help="Run end-to-end generation + RAG + audit + export")
    add_common_flags(p_run)

    p_gen = sub.add_parser("generate", help="Run generation + deterministic validation only")
    add_common_flags(p_gen)

    p_aud = sub.add_parser("audit", help="Audit an existing run by --run-id")
    add_common_flags(p_aud)

    p_res = sub.add_parser("resume", help="Resume an interrupted or partial run by --run-id")
    add_common_flags(p_res)
    p_res.add_argument("--force", action="store_true", help="Force re-run ignoring fresh checkpoints")

    p_rep = sub.add_parser("repair", help="Targeted repair & re-audit of specific chapters")
    add_common_flags(p_rep)

    p_ing = sub.add_parser("ingest", help="Verify static manifest checksums and RAG corpus index")
    p_ing.add_argument("--kb-dir", type=Path, default=None, help="Knowledge base directory")

    p_met = sub.add_parser("report", help="Aggregate systemic defect metrics across all saved runs")
    p_met.add_argument("--output-dir", type=Path, default=None, help="Output runs directory")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = PipelineConfig()

    if getattr(args, "kb_dir", None):
        config.kb_dir = args.kb_dir
    if getattr(args, "output_dir", None):
        config.output_dir = args.output_dir

    if args.command == "ingest":
        static_res = load_static_canonical_chapter(config.kb_dir)
        chunks, corpus_hash = load_corpora(config.kb_dir)
        print(f"Static Manifest Valid: {static_res.valid} (version={static_res.manifest_version}, sha256={static_res.manifest_hash[:16]}...)")
        print(f"RAG Corpus Chunks: {len(chunks)} (corpus_sha256={corpus_hash[:16]}...)")
        return 0 if static_res.valid else 2

    if args.command == "report":
        summary = aggregate_run_metrics(config.output_dir)
        print(json.dumps(summary, indent=2))
        return 0

    if args.provider:
        config.provider = args.provider
    if args.model:
        config.groq_model = args.model
    if args.max_repairs is not None:
        config.max_repair_attempts = args.max_repairs
    config.injected_faults = _parse_faults(args.inject_fault)

    if args.command in {"audit", "resume", "repair"} and not args.run_id:
        print(f"Error: --run-id is required for '{args.command}' mode.", file=sys.stderr)
        return 1

    chapter_ids = [c.strip() for c in args.chapters.split(",") if c.strip()] if args.chapters else None

    try:
        orchestrator = PipelineOrchestrator(config)
        mode = "run" if args.command == "run" else args.command
        state = orchestrator.execute(
            mode=mode,
            run_id=args.run_id,
            chapter_ids=chapter_ids,
            force_rerun=getattr(args, "force", False),
        )
    except (ProviderConfigError, FileNotFoundError, ValueError) as exc:
        print(f"Configuration/Runtime Error: {exc}", file=sys.stderr)
        return 1

    _print_summary(state, config.output_dir)
    return _exit_code_for_state(state)
