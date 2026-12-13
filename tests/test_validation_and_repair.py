"""Tests for JSON truncation/malformed recovery, placeholders, evidence, and static checks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sop_pipeline.config import DEFAULT_KB_DIR, PipelineConfig
from sop_pipeline.models import AuditVerdict, ChapterLifecycleState, PublicationStatus
from sop_pipeline.orchestrator import PipelineOrchestrator
from sop_pipeline.sources import load_static_canonical_chapter


class TestValidationAndRepair(unittest.TestCase):
    def test_malformed_truncated_json_recovered_by_repair(self) -> None:
        """Requirement 2.1.1: Malformed / truncated JSON response recovered via targeted repair."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-01": "malformed_truncated_json"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-trunc-recover")
            ch01 = state.chapters["CH-01"]
            self.assertEqual(ch01.lifecycle_state, ChapterLifecycleState.ACCEPTED)
            self.assertEqual(ch01.audit_verdict, AuditVerdict.PASS)
            self.assertEqual(ch01.repair_attempts, 1)
            self.assertEqual(state.publication_status, PublicationStatus.PUBLISHED)

    def test_malformed_truncated_json_exhausted_blocks_publication(self) -> None:
        """Requirement 2.1.1: Persistent malformed/truncated JSON marks Not generated & blocks SOP."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-01": "malformed_truncated_json_always"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-trunc-fail")
            ch01 = state.chapters["CH-01"]
            self.assertEqual(ch01.lifecycle_state, ChapterLifecycleState.NOT_GENERATED)
            self.assertEqual(ch01.audit_verdict, AuditVerdict.NOT_RUN)
            self.assertEqual(state.publication_status, PublicationStatus.PARTIAL_INCOMPLETE)

    def test_repeated_unresolved_placeholder_fails_audit_gate(self) -> None:
        """Requirement 2.1.2: Repeated unresolved placeholder in required field."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                max_repair_attempts=2,
                injected_faults={"CH-02": "repeated_placeholder"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-placeholder")
            ch02 = state.chapters["CH-02"]
            self.assertEqual(ch02.lifecycle_state, ChapterLifecycleState.ACCEPTED)
            self.assertEqual(ch02.audit_verdict, AuditVerdict.FAIL)
            self.assertEqual(ch02.repair_attempts, 2)
            self.assertTrue(
                any("GATE_UNRESOLVED_PLACEHOLDER" in g for g in ch02.audit_report.critical_gate_failures)
            )
            self.assertEqual(state.publication_status, PublicationStatus.BLOCKED_AUDIT_FAIL)

    def test_missing_evidence_triggers_critical_gate(self) -> None:
        """Requirement 2.1.3: Unsupported claim / missing evidence."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-04": "missing_evidence"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-missing-evidence")
            ch04 = state.chapters["CH-04"]
            self.assertEqual(ch04.audit_verdict, AuditVerdict.FAIL)
            self.assertTrue(
                any("GATE_MISSING_EVIDENCE" in g for g in ch04.audit_report.critical_gate_failures)
            )
            self.assertEqual(state.publication_status, PublicationStatus.BLOCKED_AUDIT_FAIL)

    def test_static_source_stale_and_missing_evidence(self) -> None:
        """Requirement 2.1.7: Static source conflict or stale version."""
        stale = load_static_canonical_chapter(DEFAULT_KB_DIR, inject_fault="static_source_conflict_or_stale")
        self.assertFalse(stale.valid)
        self.assertTrue(any(d.code == "STATIC_VERSION_STALE" for d in stale.validation_result.diagnostics))

        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-05": "static_missing_evidence"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-static-fail")
            ch05 = state.chapters["CH-05"]
            self.assertEqual(ch05.lifecycle_state, ChapterLifecycleState.STATIC)
            self.assertEqual(ch05.audit_verdict, AuditVerdict.FAIL)
            self.assertEqual(state.publication_status, PublicationStatus.BLOCKED_STATIC_ERROR)


if __name__ == "__main__":
    unittest.main()
