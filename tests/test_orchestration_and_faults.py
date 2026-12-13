"""Tests for fault isolation, continuation, resume, cross-chapter contradiction, and publication gate."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sop_pipeline.checkpoint import CheckpointStore
from sop_pipeline.config import DEFAULT_KB_DIR, PipelineConfig
from sop_pipeline.models import AuditVerdict, ChapterLifecycleState, PublicationStatus
from sop_pipeline.orchestrator import PipelineOrchestrator


class TestOrchestrationAndFaults(unittest.TestCase):
    def test_provider_timeout_exhaustion_and_continuation(self) -> None:
        """Requirements 2.1.8, 2.1.11, 2.1.13: Timeout exhaustion, continuation, and publication block."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-04": "provider_timeout_exhaustion"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-timeout")

            self.assertEqual(state.chapters["CH-04"].lifecycle_state, ChapterLifecycleState.NOT_GENERATED)
            self.assertEqual(state.chapters["CH-04"].audit_verdict, AuditVerdict.NOT_RUN)
            # Unrelated chapters continue and pass!
            for cid in ("CH-01", "CH-02", "CH-03", "CH-05", "CH-06", "CH-07"):
                self.assertEqual(state.chapters[cid].audit_verdict, AuditVerdict.PASS)
            self.assertEqual(state.publication_status, PublicationStatus.PARTIAL_INCOMPLETE)

    def test_audit_failure_without_stopping_unrelated_work(self) -> None:
        """Requirement 2.1.10: Audit failure on CH-02 without stopping CH-03..CH-07."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-02": "repeated_placeholder"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-audit-isolation")
            self.assertEqual(state.chapters["CH-02"].audit_verdict, AuditVerdict.FAIL)
            for cid in ("CH-01", "CH-03", "CH-04", "CH-05", "CH-06", "CH-07"):
                self.assertEqual(state.chapters[cid].audit_verdict, AuditVerdict.PASS)

    def test_cross_chapter_contradiction_detected(self) -> None:
        """Requirement 2.1.12: CH-03 contradicts CH-01 emergency sequencing rule."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={"CH-03": "cross_chapter_contradiction"},
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="test-contradiction")
            self.assertEqual(state.chapters["CH-01"].audit_verdict, AuditVerdict.PASS)
            ch03 = state.chapters["CH-03"]
            self.assertEqual(ch03.audit_verdict, AuditVerdict.FAIL)
            self.assertTrue(
                any("GATE_CROSS_CHAPTER_CONTRADICTION" in g for g in ch03.audit_report.critical_gate_failures)
            )
            self.assertEqual(state.publication_status, PublicationStatus.BLOCKED_AUDIT_FAIL)

    def test_resume_after_interrupted_run_and_stale_detection(self) -> None:
        """Requirement 2.1.9: Resume preserves accepted checkpoints and detects stale ones."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # Step 1: Run where CH-04 times out (simulating interrupted / incomplete run)
            cfg_fail = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=out_dir,
                injected_faults={"CH-04": "provider_timeout_exhaustion"},
            )
            state1 = PipelineOrchestrator(cfg_fail).execute(mode="run", run_id="test-resume")
            self.assertEqual(state1.publication_status, PublicationStatus.PARTIAL_INCOMPLETE)
            ch01_updated_before = state1.chapters["CH-01"].updated_at

            # Step 2: Resume with fault cleared; CH-01..03,05..07 stay untouched, CH-04 completes!
            cfg_clean = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=out_dir,
            )
            state2 = PipelineOrchestrator(cfg_clean).execute(mode="resume", run_id="test-resume")
            self.assertEqual(state2.chapters["CH-01"].updated_at, ch01_updated_before)
            self.assertEqual(state2.chapters["CH-04"].audit_verdict, AuditVerdict.PASS)
            self.assertEqual(state2.publication_status, PublicationStatus.PUBLISHED)

            # Step 3: Tamper CH-02 checkpoint input_hash -> resume detects stale checkpoint & regenerates it
            store = CheckpointStore(out_dir, "test-resume")
            loaded = store.load_run_state()
            loaded.chapters["CH-02"].input_hash = "stale-hash-000"
            store.save_run_state(loaded)

            state3 = PipelineOrchestrator(cfg_clean).execute(mode="resume", run_id="test-resume")
            self.assertNotEqual(state3.chapters["CH-02"].input_hash, "stale-hash-000")
            self.assertEqual(state3.publication_status, PublicationStatus.PUBLISHED)

    def test_section3_composite_scenario_publication_blocked(self) -> None:
        """Reproduce the exact Section 3 composite scenario: CH-01 ok, CH-02 placeholder, CH-03 contradicts, CH-04 timeout, CH-05 static fail."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg = PipelineConfig(
                provider="mock",
                kb_dir=DEFAULT_KB_DIR,
                output_dir=Path(tmp),
                injected_faults={
                    "CH-02": "repeated_placeholder",
                    "CH-03": "cross_chapter_contradiction",
                    "CH-04": "provider_timeout_exhaustion",
                    "CH-05": "static_missing_evidence",
                },
            )
            state = PipelineOrchestrator(cfg).execute(mode="run", run_id="section3-composite")
            self.assertEqual(state.chapters["CH-01"].audit_verdict, AuditVerdict.PASS)
            self.assertEqual(state.chapters["CH-02"].audit_verdict, AuditVerdict.FAIL)
            self.assertEqual(state.chapters["CH-03"].audit_verdict, AuditVerdict.FAIL)
            self.assertEqual(state.chapters["CH-04"].lifecycle_state, ChapterLifecycleState.NOT_GENERATED)
            self.assertEqual(state.chapters["CH-04"].audit_verdict, AuditVerdict.NOT_RUN)
            self.assertEqual(state.chapters["CH-05"].lifecycle_state, ChapterLifecycleState.STATIC)
            self.assertEqual(state.chapters["CH-05"].audit_verdict, AuditVerdict.FAIL)
            self.assertEqual(state.publication_status, PublicationStatus.PARTIAL_INCOMPLETE)


if __name__ == "__main__":
    unittest.main()
