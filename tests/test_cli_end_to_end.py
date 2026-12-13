"""End-to-end CLI tests covering generate, audit, resume, repair, ingest, report, and exit codes."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sop_pipeline.cli import main


class TestCliEndToEnd(unittest.TestCase):
    def test_ingest_and_full_mock_run_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc_ing = main(["ingest"])
            self.assertEqual(rc_ing, 0)

            rc_run = main(["run", "--provider", "mock", "--output-dir", tmp, "--run-id", "cli-clean"])
            self.assertEqual(rc_run, 0)

            sop_md = Path(tmp) / "cli-clean" / "artifacts" / "sop_manual.md"
            audit_md = Path(tmp) / "cli-clean" / "artifacts" / "audit_report.md"
            self.assertTrue(sop_md.exists())
            self.assertTrue(audit_md.exists())
            self.assertIn("Tele-MANAS", sop_md.read_text(encoding="utf-8"))

            rc_rep = main(["report", "--output-dir", tmp])
            self.assertEqual(rc_rep, 0)

    def test_generate_only_then_audit_then_targeted_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Generate-only with fault on CH-02
            rc_gen = main([
                "generate",
                "--provider", "mock",
                "--output-dir", tmp,
                "--run-id", "cli-flow",
                "--inject-fault", "CH-02=repeated_placeholder",
            ])
            self.assertEqual(rc_gen, 0)

            # 2. Audit-only detects CH-02 failure and blocks publication (exit code 2)
            rc_aud = main(["audit", "--output-dir", tmp, "--run-id", "cli-flow"])
            self.assertEqual(rc_aud, 2)

            # 3. Targeted repair of CH-02 without fault restores PUBLISHED status (exit code 0)
            rc_fix = main([
                "repair",
                "--provider", "mock",
                "--output-dir", tmp,
                "--run-id", "cli-flow",
                "--chapters", "CH-02",
            ])
            self.assertEqual(rc_fix, 0)

            state_data = json.loads((Path(tmp) / "cli-flow" / "run_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state_data["publication_status"], "PUBLISHED")

    def test_groq_without_api_key_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(["run", "--provider", "groq", "--output-dir", tmp, "--run-id", "no-key"])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
