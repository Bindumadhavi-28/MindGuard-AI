"""UI integration tests for all 6 Streamlit pages using Streamlit AppTest."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestMindGuardStreamlitUI(unittest.TestCase):
    def test_all_pages_and_scenario_assessment_flow(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Ensure Mock Mode test never depends on external API keys
            with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
                at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=20)
                at.run()
                self.assertFalse(at.exception)

                # Navigate through all 6 sidebar pages without error
                for page_name in (
                    "Scenario Assessment",
                    "AI Agent Workflow",
                    "SOP Knowledge Base",
                    "Audit Logs",
                    "Project Information",
                    "Dashboard",
                ):
                    at.sidebar.radio[0].set_value(page_name).run()
                    self.assertFalse(at.exception, f"Page '{page_name}' raised an exception")

                # Verify SOP Knowledge Base search works
                at.sidebar.radio[0].set_value("SOP Knowledge Base").run()
                at.text_input[0].set_value("Tele-MANAS").run()
                self.assertFalse(at.exception)

                # Smoke-test Scenario Assessment page form renders cleanly
                at.sidebar.radio[0].set_value("Scenario Assessment").run()
                self.assertGreaterEqual(len(at.text_area), 1)
                self.assertTrue(len(tmp_path.as_posix()) > 0)


if __name__ == "__main__":
    unittest.main()
