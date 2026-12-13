"""Tests for TF-IDF SOP retrieval and uploaded document ingestion."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.intake_agent import run_intake_agent
from agents.safety_triage_agent import run_safety_triage_agent
from agents.sop_retrieval_agent import run_sop_retrieval_agent
from services.retrieval_service import load_sop_documents, parse_uploaded_document, search_sop_documents

KB_PATH = ROOT_DIR / "knowledge_base" / "sample_sop.json"


class TestMindGuardRetrieval(unittest.TestCase):
    def test_tfidf_retrieval_returns_relevant_sop_and_metadata(self) -> None:
        docs = load_sop_documents(KB_PATH)
        self.assertGreaterEqual(len(docs), 4)
        matches = search_sop_documents("suicidal intent self-harm emergency escalation human", docs, top_k=3)
        self.assertGreaterEqual(len(matches), 1)
        top = matches[0]
        for key in ("title", "issuing_organization", "publication_date", "section_reference", "url", "text"):
            self.assertIn(key, top)
            self.assertTrue(top[key])

    def test_sop_retrieval_agent_includes_uploaded_txt_document(self) -> None:
        uploaded = parse_uploaded_document(
            "campus_workshop_note.txt",
            b"Fictional workshop safety procedure: involve duty safety officer immediately for any lab distress.",
        )
        self.assertEqual(uploaded["verification_status"], "Unverified Uploaded Document")

        intake = run_intake_agent(
            scenario_description="Fictional student experiences acute distress during evening engineering workshop lab.",
            category="General Support",
        )
        triage = run_safety_triage_agent(intake)
        retrieval = run_sop_retrieval_agent(
            intake_data=intake,
            triage_data=triage,
            kb_path=KB_PATH,
            extra_docs=[uploaded],
            top_k=4,
        )
        self.assertGreaterEqual(retrieval["retrieved_count"], 1)
        titles = [r["title"] for r in retrieval["retrieved_sections"]]
        self.assertTrue(any("campus_workshop_note.txt" in t for t in titles))


if __name__ == "__main__":
    unittest.main()
