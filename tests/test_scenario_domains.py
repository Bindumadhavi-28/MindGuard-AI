"""Regression tests for description-based scenario assessment and domain grounding."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sop_pipeline.config import DEFAULT_KB_DIR, PipelineConfig
from sop_pipeline.scenario import (
    _review_scenario_response,
    assess_synthetic_scenario,
    understand_scenario,
)
from sop_pipeline.web import create_app


PRIVACY_SCENARIO = (
    "A first-year engineering student discovers that another student shared private photographs and "
    "personal messages without consent on social media. Classmates are forwarding the content and "
    "making insulting comments. The student reports the incident to the college Student Affairs Office."
)


class TestScenarioDomains(unittest.TestCase):
    def test_privacy_violation_is_domain_routed_and_not_falsely_grounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            app = create_app(
                PipelineConfig(
                    provider="mock",
                    kb_dir=DEFAULT_KB_DIR,
                    output_dir=Path(tmp),
                )
            )
            client = app.test_client()
            result_response = client.post(
                "/api/assess",
                json={"scenario": PRIVACY_SCENARIO, "provider": "mock"},
            )
            self.assertEqual(result_response.status_code, 200)
            result = result_response.get_json()

            expected_domain = "Digital Privacy Violation / Online Harassment"
            self.assertEqual(result["key_info"]["primary_domain"], expected_domain)
            self.assertIn("Online Harassment / Cyberbullying", result["key_info"]["secondary_concerns"])
            self.assertIn("Institutional Complaint Handling", result["key_info"]["secondary_concerns"])
            self.assertEqual(result["response"]["scenario_domain"], expected_domain)
            self.assertEqual(result["response"]["sources"], [])

            review = result["final_review"]
            self.assertEqual(review["status"], "INCOMPLETE")
            self.assertFalse(review["completeness_passed"])
            self.assertFalse(review["grounding_validated"])
            self.assertIn("digital-privacy", " ".join(review["missing_requirements"]).lower())

            procedure = result["response"]["procedure"]
            self.assertIn("Student Affairs Office", procedure["first_responder"])
            self.assertIn("platform", procedure["platform_reporting"].lower())
            self.assertIn("do not contact or confront", " ".join(procedure["immediate_protective_actions"]).lower())
            self.assertIn("do not download", procedure["evidence_preservation"].lower())
            self.assertIn("duplicate, forward", procedure["evidence_preservation"].lower())
            response_text = json.dumps(result["response"], ensure_ascii=False).lower()
            self.assertNotIn("tele-manas", response_text)
            self.assertNotIn("hostel warden", response_text)
            self.assertNotIn("academic stress sop", response_text)
            self.assertIn("not validated", " ".join(result["audit_logs"]).lower())

            persisted = json.loads((Path(tmp) / "scenario_assessments.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted[0]["primary_domain"], expected_domain)
            self.assertFalse(persisted[0]["grounding_validated"])
            self.assertFalse(persisted[0]["completeness_passed"])

            page = client.get("/")
            self.assertIn(b"ai-grounding-status", page.data)
            self.assertIn(b"Scenario-Specific Procedure", page.data)

    def test_domain_procedures_are_distinct_and_sop_retrieval_is_filtered(self) -> None:
        scenarios = {
            "financial": (
                "A fictional student receives a suspicious fee-payment link claiming tuition is overdue, "
                "and the payment page requests a bank transfer to an unverified account.",
                "Financial Fee-Payment Fraud",
                ("fee-payment", "verify", "transaction"),
            ),
            "academic": (
                "A fictional student failed two exams and feels overwhelmed by academic pressure, "
                "asking for help planning coursework and speaking with an advisor.",
                "Academic Distress",
                ("academic", "advisor", "coursework"),
            ),
            "laboratory": (
                "A fictional chemistry student reports a chemical spill near laboratory equipment "
                "and is unsure whether anyone was exposed.",
                "Laboratory Chemical Safety",
                ("spill", "safety data sheet", "trained"),
            ),
        }
        with tempfile.TemporaryDirectory() as tmp:
            procedures: list[str] = []
            for name, (description, expected_domain, terms) in scenarios.items():
                result = assess_synthetic_scenario(
                    description,
                    PipelineConfig(provider="mock", kb_dir=DEFAULT_KB_DIR, output_dir=Path(tmp) / name),
                    save_log=False,
                )
                self.assertEqual(result["key_info"]["primary_domain"], expected_domain)
                self.assertEqual(result["response"]["scenario_domain"], expected_domain)
                self.assertFalse(result["final_review"]["grounding_validated"])
                procedure = result["response"]["procedure"]
                procedure_text = json.dumps(procedure, ensure_ascii=False).lower()
                for term in terms:
                    self.assertIn(term, procedure_text)
                procedures.append(procedure_text)

                if name in {"financial", "laboratory"}:
                    self.assertEqual(result["response"]["sources"], [])
                    self.assertEqual(result["final_review"]["status"], "INCOMPLETE")
                if name == "academic":
                    self.assertTrue(result["response"]["sources"])
                    self.assertIn("academic", " ".join(result["missing_policy_sources"]).lower())
                    self.assertEqual(result["final_review"]["status"], "INCOMPLETE")

            privacy = assess_synthetic_scenario(
                PRIVACY_SCENARIO,
                PipelineConfig(provider="mock", kb_dir=DEFAULT_KB_DIR, output_dir=Path(tmp) / "privacy"),
                save_log=False,
            )
            procedures.append(json.dumps(privacy["response"]["procedure"], ensure_ascii=False).lower())
            self.assertEqual(len(set(procedures)), 4)

    def test_other_supported_domains_and_final_review_rejects_mismatch(self) -> None:
        domain_cases = (
            ("A smoke alarm reports fire in a fictional campus lecture building.", "Fire Safety"),
            ("A fictional hostel resident reports a damaged electrical outlet leaking water.", "Hostel Infrastructure Safety"),
            ("A fictional student reports online harassment and cyberbullying in a group chat.", "Online Harassment / Cyberbullying"),
            ("A fictional student reports suicidal intent and immediate risk of self-harm.", "Emergency Escalation"),
        )
        for scenario, expected_domain in domain_cases:
            with self.subTest(expected_domain=expected_domain):
                self.assertEqual(understand_scenario(scenario)["primary_domain"], expected_domain)

        analysis = understand_scenario(PRIVACY_SCENARIO)
        review = _review_scenario_response(
            analysis,
            {
                "scenario_domain": "General Support",
                "recommended_action": "Contact a campus counsellor and refer to Tele-MANAS.",
                "guidance": [],
                "procedure": {},
            },
            [],
            "No digital privacy SOP found.",
        )
        self.assertEqual(review["status"], "BLOCKED")
        self.assertTrue(review["response_blocked"])
        self.assertFalse(review["completeness_passed"])
        self.assertFalse(review["grounding_validated"])


if __name__ == "__main__":
    unittest.main()
