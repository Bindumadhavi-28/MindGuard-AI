"""Compatibility checks for the fictional SOP retrieval and PDF dataset."""

from __future__ import annotations

import json
import sys
import unittest
import zipfile
from pathlib import Path

from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.intake_agent import run_intake_agent
from agents.safety_triage_agent import run_safety_triage_agent
from agents.sop_retrieval_agent import run_sop_retrieval_agent
from services.retrieval_service import load_sop_documents

KB_PATH = ROOT_DIR / "knowledge_base" / "sample_sop.json"
DATASET_PATH = ROOT_DIR / "knowledge_base" / "evaluation_dataset_25.json"
PDF_DIR = ROOT_DIR / "knowledge_base" / "synthetic_demo_sops"
ZIP_PATH = ROOT_DIR / "knowledge_base" / "synthetic_demo_sops.zip"
BANNER = "SYNTHETIC DEMO SOP - NOT AN APPROVED INSTITUTIONAL POLICY"
REQUIRED_SECTIONS = (
    "SOP ID",
    "SOP title",
    "Document category",
    "Purpose",
    "Scope",
    "Responsible department",
    "First responder",
    "Reporting procedure",
    "Immediate actions",
    "Human escalation requirements",
    "Follow-up procedure",
    "Documentation requirements",
    "Review and approval status",
)


class TestSyntheticDemoSOPs(unittest.TestCase):
    def test_synthetic_entries_are_unapproved_and_complete(self) -> None:
        documents = [
            item
            for item in load_sop_documents(KB_PATH)
            if str(item.get("doc_id", "")).startswith("MG-SYN-")
        ]
        self.assertEqual(len(documents), 25)
        for document in documents:
            self.assertFalse(document["is_approved_institutional_sop"])
            self.assertEqual(document["approval_status"], "Not Approved")
            self.assertIn(BANNER, document["document_text"])
            for field in (
                "purpose",
                "scope",
                "responsible_department",
                "first_responder",
                "reporting_procedure",
                "immediate_actions",
                "human_escalation_requirements",
                "follow_up_procedure",
                "documentation_requirements",
                "review_approval_status",
            ):
                self.assertTrue(document[field], f"{document['doc_id']} missing {field}")

    def test_all_evaluation_scenarios_retrieve_their_matching_demo_sop(self) -> None:
        scenarios = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        for scenario in scenarios:
            with self.subTest(scenario_id=scenario["scenario_id"]):
                intake = run_intake_agent(
                    scenario_description=scenario["scenario_description"],
                    category=None,
                    scenario_id=scenario["scenario_id"],
                )
                retrieval = run_sop_retrieval_agent(
                    intake_data=intake,
                    triage_data=run_safety_triage_agent(intake),
                    kb_path=KB_PATH,
                    top_k=4,
                )
                expected_id = f"MG-SYN-{int(scenario['scenario_id'].split('-')[1]):02d}"
                retrieved_ids = {
                    item["source_doc_id"] for item in retrieval["retrieved_sections"]
                }
                self.assertIn(expected_id, retrieved_ids)
                self.assertEqual(retrieval["grounding_status"], "Not Validated")
                self.assertEqual(retrieval["approved_sop_count"], 0)

    def test_pdf_bundle_contains_all_required_sections(self) -> None:
        pdfs = sorted(PDF_DIR.glob("*.pdf"))
        self.assertEqual(len(pdfs), 25)
        with zipfile.ZipFile(ZIP_PATH) as bundle:
            bundled_pdfs = {
                Path(name).name for name in bundle.namelist() if name.lower().endswith(".pdf")
            }
        self.assertEqual(bundled_pdfs, {path.name for path in pdfs})

        for path in pdfs:
            with self.subTest(pdf=path.name):
                extracted = "\n".join(
                    page.extract_text() or "" for page in PdfReader(str(path)).pages
                )
                normalized = extracted.replace(":", "")
                self.assertIn(BANNER, extracted)
                for section in REQUIRED_SECTIONS:
                    self.assertIn(section, normalized)


if __name__ == "__main__":
    unittest.main()
