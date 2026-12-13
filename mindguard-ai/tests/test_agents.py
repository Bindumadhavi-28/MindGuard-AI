"""Tests for MindGuard AI agents, safety invariants, Mock Mode, and audit logs."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agents.final_review_agent import run_final_review_agent, validate_case_resolution
from agents.intake_agent import run_intake_agent
from agents.response_agent import run_response_agent
from agents.safety_triage_agent import run_safety_triage_agent
from agents.sop_retrieval_agent import run_sop_retrieval_agent
from services.audit_service import (
    audit_logs_dataframe,
    load_audit_logs,
    load_scenarios,
    update_case_resolution,
)
from services.llm_service import LLMServiceError
from services.workflow_service import execute_mindguard_workflow

KB_PATH = ROOT_DIR / "knowledge_base" / "sample_sop.json"


class TestMindGuardAgents(unittest.TestCase):
    def test_intake_agent_validates_and_normalizes(self) -> None:
        res = run_intake_agent(
            scenario_description="  A fictional student feels overwhelmed with   exams and trouble sleeping. ",
            category="Emotional Distress",
            notes="Synthetic case",
        )
        self.assertTrue(res["scenario_id"].startswith("SCEN-"))
        self.assertNotIn("  ", res["normalized_description"])
        self.assertEqual(res["status"], "Completed")

    def test_intake_agent_rejects_empty_or_short_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 10 characters"):
            run_intake_agent(scenario_description="   ", category="Emotional Distress")

    def test_intake_agent_blocks_real_personal_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "synthetic scenarios only"):
            run_intake_agent(
                scenario_description="Student Name: Rahul, rahul@gmail.com needs help immediately.",
                category="Emotional Distress",
            )

    def test_safety_triage_escalates_imminent_indicators(self) -> None:
        intake = run_intake_agent(
            scenario_description="Fictional hostel resident sent a message expressing suicidal intent and self-harm.",
            category="Emergency Escalation",
        )
        triage = run_safety_triage_agent(intake)
        self.assertTrue(triage["imminent_danger"])
        self.assertTrue(triage["human_review_required"])
        self.assertIn("Immediate Human Escalation", triage["routing_status"])

    def test_safety_triage_never_claims_safe_when_keywords_absent(self) -> None:
        intake = run_intake_agent(
            scenario_description="Fictional student missed two morning classes this week and looks tired.",
            category="Academic & Preventive",
        )
        triage = run_safety_triage_agent(intake)
        self.assertFalse(triage["imminent_danger"])
        self.assertTrue(triage["human_review_required"])
        self.assertIn("safe", triage["reason"].lower())
        self.assertNotIn("low risk", triage["routing_status"].lower())

    def test_end_to_end_mock_mode_and_audit_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            result = execute_mindguard_workflow(
                scenario_description="A fictional student feels hopeless and overwhelmed with coursework.",
                category="Emotional Distress",
                notes="Synthetic walkthrough",
                scenario_id="SCEN-TEST-001",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertEqual(result["final"]["scenario_id"], "SCEN-TEST-001")
            self.assertEqual(result["final"]["human_review_required"], "Yes")
            self.assertIn("[SIMULATED", result["final"]["operational_summary"])
            self.assertEqual(len(result["steps"]), 5)

            logs = load_audit_logs(tmp_path)
            self.assertGreaterEqual(len(logs), 6)
            self.assertTrue(any("Scenario Created" in entry["action"] for entry in logs))
            self.assertTrue(all(entry["mode"] == "Mock" for entry in logs))

            scenarios = load_scenarios(tmp_path)
            self.assertEqual(len(scenarios), 1)
            self.assertEqual(scenarios[0]["case_status"], "Pending")
            df = audit_logs_dataframe(tmp_path)
            self.assertEqual(len(df), len(logs))

    def test_case_resolution_rules_block_incomplete_and_urgent_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Urgent safety case in Mock Mode must start Open (Escalation Required)
            urgent_res = execute_mindguard_workflow(
                scenario_description="Fictional hostel resident expressed suicidal intent and self-harm.",
                category="Emergency Escalation",
                notes="Synthetic drill",
                scenario_id="SCEN-URGENT-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertEqual(urgent_res["final"]["case_status"], "Open (Escalation Required)")

            # Rule 1: requires_escalation=True and Escalated=No cannot be Resolved
            r1 = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-URGENT-01",
                escalated="No",
                escalation_details="Notified warden",
                assigned_support_person="Dr. Rao",
                human_review_completed="Yes",
                requested_status="Resolved",
            )
            self.assertFalse(r1["validation"]["valid_for_closure"])
            self.assertEqual(r1["record"]["case_status"], "Open (Escalation Required)")
            self.assertIn("escalated", r1["validation"]["missing_fields"])

            # Rule 2: Empty escalation details blocks closure even if Escalated=Yes
            r2 = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-URGENT-01",
                escalated="Yes",
                escalation_details="   ",
                assigned_support_person="Dr. Rao",
                human_review_completed="Yes",
                requested_status="Resolved",
            )
            self.assertFalse(r2["validation"]["valid_for_closure"])
            self.assertEqual(r2["record"]["case_status"], "Escalated (Pending Review)")
            self.assertIn("escalation_details", r2["validation"]["missing_fields"])

            # Rule 6: Urgent case stays Escalated (Pending Review) if human review is not completed
            r6 = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-URGENT-01",
                escalated="Yes",
                escalation_details="Handed over to campus medical officer and Tele-MANAS.",
                assigned_support_person="Dr. Rao",
                human_review_completed="No",
                requested_status="Resolved",
            )
            self.assertFalse(r6["validation"]["valid_for_closure"])
            self.assertEqual(r6["record"]["case_status"], "Escalated (Pending Review)")
            self.assertIn("human_review_completed", r6["validation"]["missing_fields"])

            # Rule 5: Only resolves when ALL mandatory fields and human review are completed
            ok_urgent = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-URGENT-01",
                escalated="Yes",
                escalation_details="Handed over to campus medical officer and Tele-MANAS; family informed per SOP.",
                assigned_support_person="Dr. Rao",
                human_review_completed="Yes",
                requested_status="Resolved",
            )
            self.assertTrue(ok_urgent["validation"]["valid_for_closure"])
            self.assertEqual(ok_urgent["record"]["case_status"], "Resolved")

            # Rule 3: Missing assigned support person keeps non-urgent case Pending
            execute_mindguard_workflow(
                scenario_description="Fictional student feels overwhelmed with exam workload.",
                category="Emotional Distress",
                notes="",
                scenario_id="SCEN-DIST-02",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            r3 = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-DIST-02",
                escalated="No",
                escalation_details="Routine counselor follow-up scheduled.",
                assigned_support_person="",
                human_review_completed="Yes",
                requested_status="Resolved",
            )
            self.assertFalse(r3["validation"]["valid_for_closure"])
            self.assertEqual(r3["record"]["case_status"], "Pending")
            self.assertIn("assigned_support_person", r3["validation"]["missing_fields"])

            # Direct unit check on workflow_completed=False
            wf_check = validate_case_resolution(
                requires_escalation=False,
                escalated="No",
                escalation_details="Documented",
                assigned_support_person="Counselor A",
                human_review_completed="Yes",
                workflow_completed=False,
                requested_status="Resolved",
            )
            self.assertFalse(wf_check["valid_for_closure"])
            self.assertIn("workflow_completed", wf_check["missing_fields"])

            # Verify Escalation and Case Closure events are explicitly logged
            all_logs = load_audit_logs(tmp_path)
            self.assertTrue(any(e["execution_status"] == "Escalated" for e in all_logs))
            self.assertTrue(any(e["execution_status"] == "Closed" for e in all_logs))

    def test_response_and_final_review_agents_grounding_and_llm_error(self) -> None:
        intake = run_intake_agent(
            scenario_description="Fictional student feels distressed and unable to concentrate.",
            category="Emotional Distress",
        )
        triage = run_safety_triage_agent(intake)
        retrieval = run_sop_retrieval_agent(
            intake_data=intake,
            triage_data=triage,
            kb_path=KB_PATH,
        )
        response = run_response_agent(
            intake_data=intake,
            triage_data=triage,
            retrieval_data=retrieval,
            mock_mode=True,
        )
        self.assertEqual(response["status"], "Completed")
        self.assertTrue(response["source_supported_information"])

        # Final Review Agent must flag fabricated inline citations and unsafe claims
        tampered_response = {
            "mode_label": "Mock Mode (Simulated)",
            "operational_summary": "The person is safe [SOP-FAKE-999].",
            "generated_suggestions": ["Follow up later."],
        }
        reviewed = run_final_review_agent(
            intake_data=intake,
            triage_data=triage,
            retrieval_data=retrieval,
            response_data=tampered_response,
        )
        self.assertEqual(reviewed["human_review_required"], "Yes")
        self.assertTrue(any("SOP-FAKE-999" in w for w in reviewed["warnings"]))
        self.assertTrue(any("Safety override" in w for w in reviewed["warnings"]))

        # LLM mode without GROQ_API_KEY must raise a clean, actionable LLMServiceError
        import os

        old_key = os.environ.pop("GROQ_API_KEY", None)
        try:
            with self.assertRaises(LLMServiceError):
                run_response_agent(
                    intake_data=intake,
                    triage_data=triage,
                    retrieval_data=retrieval,
                    mock_mode=False,
                )
        finally:
            if old_key is not None:
                os.environ["GROQ_API_KEY"] = old_key


if __name__ == "__main__":
    unittest.main()
