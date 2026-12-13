"""Multi-run defect telemetry aggregator (Section 3D metrics)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from sop_pipeline.models import AuditVerdict, ChapterLifecycleState, RunState


def aggregate_run_metrics(output_dir: Path) -> dict[str, Any]:
    """Scan all saved runs and compute systemic defect metrics across runs."""
    run_files = sorted(output_dir.glob("*/run_state.json")) if output_dir.exists() else []

    total_runs = 0
    pub_status_counts: Counter[str] = Counter()
    failures_by_chapter: Counter[str] = Counter()
    failures_by_field_path: Counter[str] = Counter()
    failures_by_stage: Counter[str] = Counter()
    failures_by_model: Counter[str] = Counter()
    failures_by_prompt_version: Counter[str] = Counter()
    repair_outcomes: Counter[str] = Counter()
    static_manifest_versions: Counter[str] = Counter()

    for rf in run_files:
        state = RunState.model_validate_json(rf.read_text(encoding="utf-8"))
        total_runs += 1
        pub_status_counts[state.publication_status.value] += 1

        for cid, cp in state.chapters.items():
            if cp.static_manifest_hash:
                static_manifest_versions[cp.static_manifest_hash[:12]] += 1
            if cp.repair_attempts > 0:
                if cp.audit_verdict == AuditVerdict.PASS:
                    repair_outcomes["repaired_and_passed"] += 1
                else:
                    repair_outcomes["repair_exhausted_or_failed"] += 1

            is_failed = (
                cp.lifecycle_state == ChapterLifecycleState.NOT_GENERATED
                or cp.audit_verdict == AuditVerdict.FAIL
            )
            if is_failed:
                failures_by_chapter[cid] += 1
                failures_by_model[state.model] += 1
                failures_by_prompt_version[cp.prompt_version or "unknown"] += 1
                failures_by_stage[cp.failure_stage or "audit_gate"] += 1
                if cp.validation_result:
                    for diag in cp.validation_result.diagnostics:
                        failures_by_field_path[diag.field_path] += 1

    return {
        "total_runs": total_runs,
        "publication_statuses": dict(pub_status_counts),
        "failures_by_chapter": dict(failures_by_chapter),
        "failures_by_field_path": dict(failures_by_field_path),
        "failures_by_stage": dict(failures_by_stage),
        "failures_by_model": dict(failures_by_model),
        "failures_by_prompt_version": dict(failures_by_prompt_version),
        "repair_outcomes": dict(repair_outcomes),
        "static_manifest_hashes_seen": dict(static_manifest_versions),
    }
