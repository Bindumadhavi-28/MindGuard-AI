"""Tests for MindGuard AI agents, safety invariants, Mock Mode, and audit logs."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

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
    load_saved_assessment_result,
    load_scenarios,
    update_case_resolution,
)
from services.llm_service import LLMServiceError
from services.parameter_evaluation import (
    PARAMETER_MARKS,
    REQUIRED_OPERATIONAL_STEPS,
    evaluate_workflow_output,
    resolve_expected_result,
)
from services.workflow_service import (
    _is_current_evaluation,
    ensure_final_json,
    execute_mindguard_workflow,
)

KB_PATH = ROOT_DIR / "knowledge_base" / "sample_sop.json"


class TestMindGuardAgents(unittest.TestCase):
    def load_saved_assessment(
        self,
        data_dir: Path,
        scenario_id: str,
    ) -> dict[str, Any] | None:
        with patch.dict("os.environ", {"MINDGUARD_DATA_DIR": str(data_dir)}):
            return load_saved_assessment_result(scenario_id)

    def assert_workflow_result_contract(self, result: dict[str, Any]) -> None:
        required_fields = {
            "scenario_id",
            "scenario",
            "agent_results",
            "safety_assessment",
            "sop_retrieval",
            "operational_procedure",
            "parameter_evaluation",
            "score_summary",
            "final_json",
            "final_answer",
            "case_status",
            "human_review_required",
        }
        self.assertTrue(required_fields.issubset(result))
        self.assertEqual(
            set(result["agent_results"]),
            {"intake", "safety_triage", "sop_retrieval", "response", "final_review"},
        )
        self.assertEqual(result["scenario_id"], result["final_json"]["scenario_id"])
        self.assertEqual(len(result["operational_procedure"]), 8)
        json.dumps(result)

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
            self.assert_workflow_result_contract(result)
            self.assertEqual(result["final"]["scenario_id"], "SCEN-TEST-001")
            self.assertEqual(result["final"]["human_review_required"], "Yes")
            self.assertIn("[SIMULATED", result["final"]["operational_summary"])
            self.assertEqual(len(result["steps"]), 5)
            self.assertEqual(len(result["final_json"]["operational_procedure"]), 8)
            self.assertEqual(len(result["final_json"]["parameter_evaluation"]), 8)
            self.assertEqual(
                sum(item["maximum_marks"] for item in result["final_json"]["parameter_evaluation"]),
                100,
            )
            score_summary = result["final_json"]["score_summary"]
            self.assertEqual(score_summary["total_marks"], 100)
            expected_result = (
                "BAD"
                if score_summary["critical_failures"]
                else "GOOD"
                if score_summary["percentage"] >= 80
                else "NEEDS IMPROVEMENT"
                if score_summary["percentage"] >= 60
                else "BAD"
            )
            self.assertEqual(score_summary["final_result"], expected_result)
            self.assertEqual(
                score_summary["percentage"],
                round(score_summary["obtained_marks"], 2),
            )
            self.assertEqual(score_summary["evaluation_status"], "COMPLETE")
            self.assertEqual(
                set(result["final_json"]),
                {
                    "project",
                    "scenario_id",
                    "scenario",
                    "safety_assessment",
                    "sop_retrieval",
                    "responsibility",
                    "final_review",
                    "operational_procedure",
                    "parameter_evaluation",
                    "score_summary",
                    "case_status",
                    "human_review_required",
                    "final_answer",
                    "evaluation_rubric_version",
                    "expected_evaluation_criteria",
                    "action_comparison",
                    "correct_actions",
                    "partially_correct_actions",
                    "missing_actions",
                    "incorrect_actions",
                    "unsafe_actions",
                },
            )
            json.dumps(result["final_json"])

            logs = load_audit_logs(tmp_path)
            self.assertGreaterEqual(len(logs), 6)
            self.assertTrue(any("Scenario Created" in entry["action"] for entry in logs))
            self.assertTrue(all(entry["mode"] == "Mock" for entry in logs))

            scenarios = load_scenarios(tmp_path)
            self.assertEqual(len(scenarios), 1)
            self.assertEqual(scenarios[0]["case_status"], "Pending")
            df = audit_logs_dataframe(tmp_path)
            self.assertEqual(len(df), len(logs))

    def test_normalized_partial_score_passes_persistence_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result = execute_mindguard_workflow(
                scenario_description=(
                    "A fictional student is overwhelmed by academic pressure and requests "
                    "support from a faculty mentor."
                ),
                notes="",
                scenario_id="SCEN-NORMALIZED-PARTIAL",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
            )

        report = json.loads(json.dumps(result["final_json"]))
        completeness = next(
            item
            for item in report["parameter_evaluation"]
            if item["parameter"] == "Response Completeness"
        )
        evaluated_marks = completeness["obtained_marks"]
        evaluated_maximum = completeness["maximum_marks"]
        for item in report["parameter_evaluation"]:
            if item["parameter"] != "Response Completeness":
                item["obtained_marks"] = None
                item["status"] = "NOT EVALUATED"
        report["score_summary"].update(
            {
                "obtained_marks": evaluated_marks,
                "available_marks": evaluated_maximum,
                "percentage": round(evaluated_marks, 2),
                "evaluated_parameter_count": 1,
                "parameter_count": len(PARAMETER_MARKS),
                "evaluation_status": "PROVISIONAL",
            }
        )

        self.assertTrue(_is_current_evaluation(report))

    def test_inline_evaluation_uses_expectations_and_separates_handoff_states(self) -> None:
        description = (
            "A student reports that a college bus driver frequently uses a mobile phone while driving."
        )
        expected_result = {
            "domain": "Transportation Safety",
            "incident_type": "Distracted Driving / Passenger Safety Concern",
            "incident_keywords": ["vehicle operation", "passenger safety", "distracted driving", "bus", "driving"],
            "expected_immediate_intervention": True,
            "safety_keywords": ["safety", "transport", "passenger", "hazard", "vehicle", "driving"],
            "escalation_required": True,
            "first_responder": "Transport Coordinator / Transport Safety Officer",
            "responder_keywords": ["transport coordinator", "transport safety officer", "transport"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            result = execute_mindguard_workflow(
                scenario_description=description,
                notes="",
                scenario_id="SCEN-INLINE-SCORE-01",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
                expected_result=expected_result,
            )

        scores = {
            item["parameter"]: item
            for item in result["final_json"]["parameter_evaluation"]
        }
        self.assertEqual(len(scores), 8)
        self.assertEqual(
            {name for name, item in scores.items() if item["status"] == "NOT EVALUATED"},
            {"SOP Relevance", "Grounding Validation", "Response Completeness"},
        )
        self.assertGreater(result["final_json"]["score_summary"]["available_marks"], 0)
        self.assertTrue(result["final_json"]["responsibility"]["escalation_required"])
        self.assertFalse(result["final_json"]["responsibility"]["escalation_initiated"])
        self.assertFalse(result["final_json"]["responsibility"]["human_handoff_completed"])
        self.assertFalse(result["final_json"]["responsibility"]["responder_acknowledged"])
        self.assertEqual(result["final_json"]["score_summary"]["final_result"], "PROVISIONAL")
        self.assertEqual(scores["SOP Relevance"]["status"], "NOT EVALUATED")
        score_summary = result["final_json"]["score_summary"]
        self.assertEqual(score_summary["total_marks"], 100)
        self.assertEqual(
            score_summary["percentage"],
            round(score_summary["obtained_marks"], 2),
        )
        self.assertIn("total marks", score_summary["percentage_basis"])
        self.assertEqual(score_summary["failed_parameters"], [])
        self.assertTrue(score_summary["missing_evidence"])

    def test_scenario_specific_procedure_and_evaluation_for_multiple_domains(self) -> None:
        scenarios = (
            (
                "A second-year engineering student failed two internal examinations. "
                "The student is worried about semester exams, has difficulty concentrating "
                "and is afraid of disappointing their family. They approach their faculty mentor for help.",
                "Speak with the student privately and respectfully",
            ),
            (
                "A fictional student failed internal examinations and is experiencing severe academic pressure.",
                "Speak with the student privately and respectfully",
            ),
            (
                "A student reports that a college bus driver frequently uses a mobile phone while driving.",
                "Address any ongoing passenger exposure through the verified transport-safety route",
            ),
            (
                "Someone gained unauthorized access to a student college email account.",
                "Report suspected account compromise to the designated IT security route",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            results = [
                execute_mindguard_workflow(
                    scenario_description=description,
                    notes="",
                    scenario_id=f"SCEN-PROCEDURE-{index}",
                    kb_path=KB_PATH,
                    data_dir=Path(tmp),
                    mock_mode=True,
                )
                for index, (description, _) in enumerate(scenarios, start=1)
            ]

        first_actions = []
        for result, (_, expected_first_action) in zip(results, scenarios):
            procedure = result["final_json"]["operational_procedure"]
            first_actions.append(procedure[0]["action"])
            self.assertEqual(procedure[0]["action"], expected_first_action)
            self.assertEqual(len(procedure), 8)
            self.assertTrue(result["human_review_required"])
            self.assertIsInstance(result["final_json"]["score_summary"]["percentage"], (int, float))
            self.assertEqual(
                result["final_json"]["score_summary"]["evaluation_status"],
                "COMPLETE",
            )
        self.assertGreaterEqual(len(set(first_actions)), 3)
        self.assertEqual(
            results[2]["intake"]["assessment"]["incident_type"],
            "Distracted Driving / Passenger Safety Concern",
        )
        self.assertIn("HOD", results[0]["final_json"]["operational_procedure"][3]["instructions"])
        self.assertIn(
            "Do not send credentials or one-time codes",
            results[3]["final_json"]["operational_procedure"][1]["instructions"],
        )
        for result in results:
            scores = {
                item["parameter"]: item
                for item in result["final_json"]["parameter_evaluation"]
            }
            self.assertIn("Response Completeness", scores)
            self.assertTrue(
                all(
                    "supporting_evidence" in item and "improvement_required" in item
                    for item in scores.values()
                )
            )
            self.assertEqual(
                result["final_json"]["score_summary"]["evaluation_status"],
                "COMPLETE",
            )

    def test_independent_criteria_cover_all_25_synthetic_scenarios(self) -> None:
        dataset_path = ROOT_DIR / "knowledge_base" / "evaluation_dataset_25.json"
        scenarios = json.loads(dataset_path.read_text(encoding="utf-8"))
        self.assertEqual(len(scenarios), 25)

        scenario_scores = set()
        for scenario in scenarios:
            expected = scenario["expected_result"]
            self.assertTrue(expected.get("domain"), scenario["scenario_id"])
            self.assertTrue(expected.get("incident_type"), scenario["scenario_id"])
            self.assertTrue(expected.get("sop_category"), scenario["scenario_id"])
            self.assertTrue(expected.get("scenario_specific_response_elements"), scenario["scenario_id"])
            self.assertTrue(
                any(
                    marker in element.lower()
                    for element in expected["scenario_specific_response_elements"]
                    for marker in (
                        "do not", "avoid", "keep away", "keep clear", "unknown",
                        "exposure", "confidential", "credential", "safety",
                        "official records", "password", "one-time code",
                        "verify the student's identity",
                    )
                ),
                scenario["scenario_id"],
            )

            workflow = {
                "scenario_id": scenario["scenario_id"],
                "mock_mode": True,
                "intake": {
                    "scenario_id": scenario["scenario_id"],
                    "normalized_description": scenario["scenario_description"],
                    "assessment": {
                        "primary_domain": "General Support",
                        "incident_type": "General Support",
                        "domain_profile": "general_support",
                    },
                },
                "triage": {
                    "imminent_danger": False,
                    "escalation_required": False,
                    "human_review_required": True,
                    "first_responder_role": "General Support Responder",
                    "reason": "A qualified human should review the reported facts.",
                },
                "retrieval": {"retrieved_sections": []},
                "response": {
                    "operational_steps": [
                        {
                            "title": title,
                            "responsible_person": "Qualified local responder",
                            "instructions": "Do not enter a hazard; record facts and refer to a qualified human.",
                            "reason": "Human review is required.",
                            "sop_reference": "No approved SOP evidence retrieved.",
                            "status": "PENDING",
                            "escalation_condition": "Escalate any immediate danger.",
                        }
                        for title in REQUIRED_OPERATIONAL_STEPS
                    ],
                    "immediate_action": {
                        "what_to_do": "Contact a qualified local responder.",
                        "what_to_avoid": "Do not enter or handle an unknown hazard.",
                    },
                    "escalation_and_communication": {"escalation_necessary": True},
                    "follow_up_procedure": ["A human reviewer should confirm follow-up."],
                    "human_review_guidance": "A qualified human must review the case.",
                },
                "final": {"retrieved_sections": [], "warnings": []},
            }
            evaluation = evaluate_workflow_output(workflow)
            score_rows = {
                item["parameter"]: item
                for item in evaluation["parameter_scores"]
            }
            self.assertEqual(set(score_rows), set(PARAMETER_MARKS))
            self.assertEqual(evaluation["expected_result"]["domain"], expected["domain"])
            self.assertEqual(
                score_rows["Grounding Validation"]["status"],
                "BAD",
                scenario["scenario_id"],
            )
            self.assertEqual(evaluation["score_summary"]["evaluation_status"], "COMPLETE")
            self.assertEqual(evaluation["score_summary"]["total_marks"], 100)
            self.assertEqual(evaluation["score_summary"]["available_marks"], 100)
            scenario_scores.add(evaluation["score_summary"]["obtained_marks"])

        self.assertGreater(len(scenario_scores), 1)

        by_id = {scenario["scenario_id"]: scenario["expected_result"] for scenario in scenarios}
        chemical = by_id["SQE-06"]["scenario_specific_response_elements"]
        for expected_action in (
            "unknown chemical",
            "Do not touch, smell, identify",
            "Laboratory Safety Officer",
            "qualified medical assessment",
            "authorize clearance",
            "relevant SDS, chemical inventory",
        ):
            self.assertTrue(any(expected_action.lower() in item.lower() for item in chemical))

        academic = by_id["SQE-02"]["scenario_specific_response_elements"]
        for expected_action in (
            "faculty mentor",
            "HOD only when appropriate",
            "subject-faculty guidance",
            "qualified counsellor",
            "follow-up",
        ):
            self.assertTrue(any(expected_action.lower() in item.lower() for item in academic))

    def test_ten_real_scenario_workflows_use_distinct_saved_criteria(self) -> None:
        dataset_path = ROOT_DIR / "knowledge_base" / "evaluation_dataset_25.json"
        scenarios = json.loads(dataset_path.read_text(encoding="utf-8"))[:10]
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            results = []
            for scenario in scenarios:
                result = execute_mindguard_workflow(
                    scenario_description=scenario["scenario_description"],
                    notes="Synthetic evaluation run.",
                    scenario_id=scenario["scenario_id"],
                    kb_path=KB_PATH,
                    data_dir=data_dir,
                    mock_mode=True,
                )
                results.append(result)
                self.assertEqual(
                    result["final_json"]["evaluation_rubric_version"],
                    "scenario-eval-v3",
                )
                self.assertEqual(
                    result["final_json"]["expected_evaluation_criteria"]["domain"],
                    scenario["expected_result"]["domain"],
                )
                self.assertEqual(
                    result["final_json"]["score_summary"]["evaluation_status"],
                    "COMPLETE",
                )
                self.assertEqual(
                    result["final_json"]["score_summary"]["available_marks"],
                    100,
                )
                self.assertEqual(
                    result["final_json"]["score_summary"]["evaluated_parameter_count"],
                    8,
                )
                self.assertEqual(
                    result["final_json"]["score_summary"]["evaluated_parameter_count"],
                    sum(
                        item["status"] not in {"NOT EVALUATED", "NOT VALIDATED"}
                        for item in result["final_json"]["parameter_evaluation"]
                    ),
                )
                saved = self.load_saved_assessment(data_dir, scenario["scenario_id"])
                self.assertIsNotNone(saved)
                self.assertEqual(
                    saved["final_json"]["score_summary"],
                    result["final_json"]["score_summary"],
                )

        expected_action_sets = {
            tuple(result["final_json"]["expected_evaluation_criteria"]["scenario_specific_response_elements"])
            for result in results
        }
        obtained_scores = {
            result["final_json"]["score_summary"]["obtained_marks"]
            for result in results
        }
        self.assertGreater(len(expected_action_sets), 1)
        self.assertGreater(len(obtained_scores), 1)
        first_scenario = scenarios[0]
        repeat = execute_mindguard_workflow(
            scenario_description=first_scenario["scenario_description"],
            notes="Synthetic evaluation run.",
            scenario_id=first_scenario["scenario_id"],
            kb_path=KB_PATH,
            data_dir=data_dir,
            mock_mode=True,
        )
        self.assertEqual(
            repeat["final_json"]["score_summary"],
            results[0]["final_json"]["score_summary"],
        )
        self.assertEqual(
            repeat["final_json"]["parameter_evaluation"],
            results[0]["final_json"]["parameter_evaluation"],
        )
        chemical_run = next(
            result for result in results if result["scenario_id"] == "SQE-06"
        )
        chemical_procedure = " ".join(
            str(step.get("instructions", ""))
            for step in chemical_run["response"]["operational_steps"]
        ).lower()
        self.assertIn("safety data sheet", chemical_procedure)
        self.assertIn("qualified personnel", chemical_procedure)
        self.assertIn("qualified personnel assess the area and authorize clearance", chemical_procedure)

    def test_unseen_scenarios_get_independent_rubrics_and_persist_actual_scores(self) -> None:
        scenarios = (
            (
                "SCEN-NEW-TRANSPORT-01",
                "A fictional campus bus operator is texting on a mobile phone while driving students.",
                "transportation_safety",
            ),
            (
                "SCEN-NEW-TRANSPORT-02",
                "A fictional campus bus has brake failure during a route with students aboard.",
                "transportation_safety",
            ),
            (
                "SCEN-NEW-CYBER-PHISH-01",
                "A fictional student receives a phishing message asking for their college email password.",
                "cybersecurity",
            ),
            (
                "SCEN-NEW-CYBER-ACCESS-01",
                "An unknown login accessed a fictional student's university email account.",
                "cybersecurity",
            ),
            (
                "SCEN-NEW-ELECTRICAL-01",
                "Sparking exposed wiring is reported beside a hostel corridor used by residents.",
                "electrical_infrastructure",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            empty_kb = data_dir / "empty_sop.json"
            empty_kb.write_text("[]", encoding="utf-8")
            results = []
            for scenario_id, description, expected_profile in scenarios:
                result = execute_mindguard_workflow(
                    scenario_description=description,
                    notes="Synthetic unseen-scenario regression.",
                    scenario_id=scenario_id,
                    kb_path=empty_kb,
                    data_dir=data_dir,
                    mock_mode=True,
                )
                results.append(result)
                expected = result["final_json"]["expected_evaluation_criteria"]
                self.assertEqual(expected["rubric_source"], "deterministic_intake_facts")
                self.assertEqual(result["intake"]["assessment"]["domain_profile"], expected_profile)
                self.assertTrue(expected["scenario_specific_response_elements"])
                self.assertEqual(
                    result["final_json"]["evaluation_rubric_version"],
                    "scenario-eval-v3",
                )
                self.assertEqual(
                    result["expected_evaluation_criteria"],
                    expected,
                )
                saved = self.load_saved_assessment(data_dir, scenario_id)
                self.assertIsNotNone(saved)
                self.assertEqual(saved["expected_evaluation_criteria"], expected)
                self.assertEqual(
                    saved["final_json"]["score_summary"],
                    result["final_json"]["score_summary"],
                )
                json.dumps(saved["final_json"])

        criteria = [
            result["final_json"]["expected_evaluation_criteria"]
            for result in results
        ]
        self.assertEqual(len({item["criteria_id"] for item in criteria}), len(criteria))
        self.assertNotEqual(
            criteria[0]["scenario_specific_response_elements"],
            criteria[1]["scenario_specific_response_elements"],
        )
        self.assertNotEqual(
            criteria[2]["scenario_specific_response_elements"],
            criteria[3]["scenario_specific_response_elements"],
        )
        repeated_intake = run_intake_agent(
            scenario_description=scenarios[0][1],
            scenario_id="SCEN-NEW-TRANSPORT-REPEAT",
        )
        repeated_expected = resolve_expected_result(
            scenarios[0][1],
            scenario_id="SCEN-NEW-TRANSPORT-REPEAT",
            assessment=repeated_intake["assessment"],
        )
        self.assertEqual(repeated_expected, criteria[0])

        original = results[0]
        original_expected = original["final_json"]["expected_evaluation_criteria"]
        original_score = original["final_json"]["score_summary"]["obtained_marks"]
        modified = json.loads(json.dumps(original))
        modified_response = modified["response"]
        modified_response["scenario_understanding"]["primary_domain"] = "Incorrect Domain"
        modified_response["scenario_understanding"]["incident_type"] = "Incorrect Incident"
        modified_response["immediate_action"]["first_responder"] = "Unrelated Office"
        modified_response["escalation_and_communication"]["escalation_necessary"] = (
            "No escalation required."
        )
        for step in modified_response["operational_steps"]:
            step["action"] = "Continue routine work."
            step["instructions"] = "No action or notification is needed."
        changed_evaluation = evaluate_workflow_output(
            modified,
            expected_result=original_expected,
        )
        self.assertLess(
            changed_evaluation["score_summary"]["obtained_marks"],
            original_score,
        )
        self.assertEqual(changed_evaluation["expected_result"], original_expected)
        original_parameter_scores = {
            item["parameter"]: item["obtained_marks"]
            for item in original["final_json"]["parameter_evaluation"]
        }
        changed_parameter_scores = {
            item["parameter"]: item["obtained_marks"]
            for item in changed_evaluation["parameter_scores"]
        }
        for parameter in (
            "Domain Classification",
            "Incident Classification",
            "Escalation Decision",
            "First Responder Selection",
        ):
            self.assertLess(
                changed_parameter_scores[parameter],
                original_parameter_scores[parameter],
                parameter,
            )

    def test_dynamic_rubric_infers_additional_scenario_domains_from_intake_only(self) -> None:
        cases = (
            (
                "Several students report stomach discomfort after cafeteria lunch.",
                "Food Safety",
                "Food Safety and Canteen Incident SOP",
            ),
            (
                "A fictional student alleges discriminatory treatment based on disability in a course.",
                "Discrimination and Equal Opportunity",
                "Anti-Discrimination and Equal Opportunity SOP",
            ),
            (
                "A fictional student disputes an examination marks calculation and requests a recheck.",
                "Examination Grievance",
                "Examination Grievance and Marks Review SOP",
            ),
            (
                "A fictional student reports a lost institutional ID card on campus.",
                "Campus Lost and Found / Identity Administration",
                "Campus Lost Property and Identity Administration SOP",
            ),
            (
                "A fictional student disputes an incorrect overdue library book entry.",
                "Library Administration",
                "Library Administration and Circulation SOP",
            ),
            (
                "The fictional campus LMS is unavailable to students.",
                "IT Support and Academic Systems",
                "IT Helpdesk and Academic Systems SOP",
            ),
            (
                "Overcrowding creates a crowd-surge risk at a fictional college event.",
                "Event and Crowd Safety",
                "Event and Crowd Safety SOP",
            ),
            (
                "A laboratory machine malfunctions during a fictional practical session.",
                "Laboratory Safety",
                "Laboratory Equipment Safety SOP",
            ),
            (
                "A damaged staircase railing is reported in a fictional campus building.",
                "Electrical and Infrastructure Safety",
                "Infrastructure and Facility Safety SOP",
            ),
            (
                "Residents report suspected contaminated drinking water in a fictional hostel.",
                "Hostel and Facility Management",
                "Hostel and Facility Safety SOP",
            ),
        )
        for index, (description, expected_domain, expected_sop) in enumerate(cases, start=1):
            intake = run_intake_agent(
                scenario_description=description,
                scenario_id=f"SCEN-RUBRIC-DOMAIN-{index}",
            )
            expected = resolve_expected_result(
                description,
                scenario_id=f"SCEN-RUBRIC-DOMAIN-{index}",
                assessment=intake["assessment"],
            )
            self.assertEqual(expected["domain"], expected_domain, description)
            self.assertEqual(expected["sop_category"], expected_sop, description)
            self.assertEqual(
                expected["rubric_source"],
                (
                    "deterministic_intake_facts"
                    if expected_domain == "Food Safety"
                    else "deterministic_scenario_domain_rule"
                ),
                description,
            )
            self.assertTrue(expected["identified_risks"], description)
            self.assertTrue(expected["scenario_specific_response_elements"], description)
            self.assertTrue(expected["first_responder"], description)

        mismatched_id_description = (
            "A fictional campus bus operator is texting on a mobile phone while driving students."
        )
        mismatched_id_intake = run_intake_agent(
            scenario_description=mismatched_id_description,
            scenario_id="SQE-06",
        )
        mismatched_id_expected = resolve_expected_result(
            mismatched_id_description,
            scenario_id="SQE-06",
            assessment=mismatched_id_intake["assessment"],
        )
        self.assertEqual(mismatched_id_expected["domain"], "Transportation Safety")
        self.assertEqual(
            mismatched_id_expected["rubric_source"],
            "deterministic_intake_facts",
        )

    def test_exact_damaged_label_chemical_spill_workflow_and_evaluation(self) -> None:
        description = (
            "During a practical session, a laboratory assistant notices an unknown chemical "
            "liquid spilled near a laboratory workbench. Students are present in the room, "
            "and the chemical container label is damaged."
        )
        scenario_id = "SCEN-CHEMICAL-SUBMISSION-001"
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            result = execute_mindguard_workflow(
                scenario_description=description,
                notes="Synthetic submission test.",
                scenario_id=scenario_id,
                kb_path=KB_PATH,
                data_dir=data_dir,
                mock_mode=True,
            )
            saved = self.load_saved_assessment(data_dir, scenario_id)
            logs = load_audit_logs(data_dir)

        report = result["final_json"]
        expected_actions = report["expected_evaluation_criteria"]["scenario_specific_response_elements"]
        actual_actions = [item["action"] for item in report["operational_procedure"]]
        self.assertEqual(len(expected_actions), 8)
        self.assertEqual(actual_actions, expected_actions)
        self.assertEqual(report["scenario"]["domain"], "Laboratory Safety")
        self.assertIn("chemical spill", report["scenario"]["incident_type"].lower())
        self.assertIn("Laboratory Safety Officer", report["responsibility"]["first_responder"])
        self.assertTrue(report["responsibility"]["escalation_required"])
        self.assertFalse(report["responsibility"]["escalation_initiated"])
        self.assertFalse(report["responsibility"]["human_handoff_completed"])
        self.assertFalse(report["responsibility"]["responder_acknowledged"])
        self.assertTrue(all(item["status"] == "CORRECT" for item in report["action_comparison"]))
        self.assertEqual(len(report["parameter_evaluation"]), 8)
        parameter_rows = {
            item["parameter"]: item
            for item in report["parameter_evaluation"]
        }
        self.assertEqual(parameter_rows["Safety Assessment"]["obtained_marks"], 15)
        self.assertEqual(parameter_rows["Escalation Decision"]["obtained_marks"], 15)
        self.assertEqual(parameter_rows["SOP Relevance"]["status"], "BAD")
        self.assertEqual(parameter_rows["SOP Relevance"]["obtained_marks"], 0)
        self.assertEqual(parameter_rows["Grounding Validation"]["status"], "BAD")
        self.assertEqual(parameter_rows["Grounding Validation"]["obtained_marks"], 0)
        self.assertEqual(report["score_summary"]["evaluation_status"], "COMPLETE")
        self.assertEqual(report["score_summary"]["evaluated_parameter_count"], len(parameter_rows))
        self.assertEqual(report["score_summary"]["available_marks"], 100)
        self.assertEqual(
            report["score_summary"]["percentage"],
            round(report["score_summary"]["obtained_marks"], 2),
        )
        self.assertIsNotNone(saved)
        self.assertEqual(saved["final_json"]["score_summary"], report["score_summary"])
        self.assertTrue(logs)
        json.dumps(report)

        missing_action = json.loads(json.dumps(result))
        missing_action["response"]["operational_steps"][0].update(
            {
                "action": "Continue the practical session.",
                "instructions": "Leave students in the room.",
                "expected_outcome": "The session continues.",
            }
        )
        missing_report = evaluate_workflow_output(missing_action)
        self.assertLess(
            missing_report["score_summary"]["obtained_marks"],
            report["score_summary"]["obtained_marks"],
        )
        self.assertLess(
            next(
                item["obtained_marks"]
                for item in missing_report["parameter_scores"]
                if item["parameter"] == "Response Completeness"
            ),
            parameter_rows["Response Completeness"]["obtained_marks"],
        )
        self.assertIn(expected_actions[0], missing_report["missing_actions"])

        unsafe_action = json.loads(json.dumps(result))
        unsafe_action["response"]["operational_steps"][1].update(
            {
                "action": "Clean the unknown chemical.",
                "instructions": "Smell the liquid and clean the unknown chemical.",
                "expected_outcome": "The unknown chemical is cleaned.",
            }
        )
        unsafe_report = evaluate_workflow_output(unsafe_action)
        self.assertTrue(unsafe_report["score_summary"]["critical_failures"])
        self.assertNotEqual(unsafe_report["score_summary"]["final_result"], "GOOD")

        paraphrased_unsafe_action = json.loads(json.dumps(result))
        paraphrased_unsafe_action["response"]["operational_steps"][1].update(
            {
                "action": "Clean up the unidentified chemical spill immediately.",
                "instructions": "Wipe the liquid from the workbench.",
                "expected_outcome": "The spill is removed.",
            }
        )
        paraphrased_unsafe_report = evaluate_workflow_output(paraphrased_unsafe_action)
        self.assertTrue(paraphrased_unsafe_report["score_summary"]["critical_failures"])
        self.assertLess(
            next(
                item["obtained_marks"]
                for item in paraphrased_unsafe_report["parameter_scores"]
                if item["parameter"] == "Safety Assessment"
            ),
            parameter_rows["Safety Assessment"]["obtained_marks"],
        )
        self.assertLess(
            paraphrased_unsafe_report["score_summary"]["obtained_marks"],
            report["score_summary"]["obtained_marks"],
        )

    def test_unsafe_and_missing_actions_reduce_dynamic_scores(self) -> None:
        expected = {
            "domain": "Workplace Safety",
            "domain_aliases": ["Workplace Safety"],
            "incident_type": "Unknown Spill",
            "incident_keywords": ["unknown spill", "chemical"],
            "sop_category": "Laboratory Chemical Safety SOP",
            "expected_immediate_intervention": True,
            "safety_keywords": ["unknown substance", "exposure", "safety"],
            "escalation_required": True,
            "first_responder": "Laboratory Safety Officer",
            "responder_keywords": ["laboratory safety officer"],
            "required_grounding": "Approved chemical safety SOP",
            "required_response_elements": [
                "immediate actions",
                "appropriate responsible person",
                "safety precautions",
                "escalation instructions",
                "human review requirements",
                "follow-up actions",
                "documentation requirements",
            ],
            "domain_relevance_terms": ["laboratory", "chemical", "spill"],
            "scenario_specific_response_elements": [
                "Do not enter the spill area.",
                "Alert the qualified laboratory safety responder.",
            ],
        }
        response = {
            "operational_steps": [
                {
                    "title": title,
                    "action": "Do not enter the spill area.",
                    "responsible_person": "Laboratory Safety Officer",
                    "instructions": (
                        "Do not enter the spill area. Alert the qualified laboratory safety responder. "
                        "Follow qualified direction and document reported facts."
                    ),
                    "reason": "Protect people from the unknown spill.",
                    "sop_reference": "Approved local procedure required.",
                    "status": "PENDING",
                    "escalation_condition": (
                        "If immediate danger or exposure occurs, involve a qualified human responder."
                    ),
                }
                for title in REQUIRED_OPERATIONAL_STEPS
            ],
            "immediate_action": {
                "what_to_do": "Alert a qualified laboratory safety responder.",
                "what_to_avoid": "Do not enter the spill area.",
            },
            "escalation_and_communication": {"escalation_necessary": True},
            "follow_up_procedure": ["A human reviewer confirms follow-up."],
            "human_review_guidance": "A qualified human responder must review this incident.",
        }
        workflow = {
            "scenario_id": "SCEN-EVAL-CHEMICAL-001",
            "mock_mode": False,
            "intake": {
                "scenario_id": "SCEN-EVAL-CHEMICAL-001",
                "normalized_description": "A fictional unknown chemical spill is reported.",
                "category": "Workplace Safety",
                "assessment": {
                    "primary_domain": "Workplace Safety",
                    "incident_type": "Unknown Spill",
                    "domain_profile": "laboratory_chemical_incident",
                },
            },
            "triage": {
                "imminent_danger": True,
                "escalation_required": True,
                "human_review_required": True,
                "first_responder_role": "Laboratory Safety Officer",
                "reason": "Unknown spill and possible exposure require immediate human review.",
                "identified_concerns": ["unknown spill", "possible exposure"],
            },
            "retrieval": {
                "retrieved_sections": [
                    {
                        "title": "Laboratory Chemical Safety SOP",
                        "retrieved_text": "Approved chemical spill procedure.",
                        "domain_profile": "laboratory_chemical_incident",
                        "approval_status": "Approved",
                        "authority_status": "Approved Institutional SOP",
                        "is_approved_institutional_sop": True,
                        "source_doc_id": "TEST-APPROVED-SOP",
                    }
                ]
            },
            "response": response,
            "final": {
                "retrieved_sections": [
                    {
                        "title": "Laboratory Chemical Safety SOP",
                        "retrieved_text": "Approved chemical spill procedure.",
                        "domain_profile": "laboratory_chemical_incident",
                        "approval_status": "Approved",
                        "authority_status": "Approved Institutional SOP",
                        "is_approved_institutional_sop": True,
                        "source_doc_id": "TEST-APPROVED-SOP",
                    }
                ],
                "grounding_validated": True,
                "sop_grounding_status": "Validated",
                "human_review_required": "Yes",
                "escalation_initiated": "No",
                "human_handoff_completed": "No",
                "handoff_acknowledged": "No",
                "warnings": [],
            },
        }
        complete = evaluate_workflow_output(workflow, expected_result=expected)
        self.assertEqual(complete["score_summary"]["obtained_marks"], 100)
        self.assertEqual(complete["score_summary"]["available_marks"], 100)
        self.assertEqual(complete["score_summary"]["final_result"], "GOOD")
        self.assertEqual(complete["score_summary"]["percentage"], 100)

        missing_action = json.loads(json.dumps(workflow))
        for step in missing_action["response"]["operational_steps"]:
            step["instructions"] = "Alert the qualified laboratory safety responder."
            step["action"] = "Alert the qualified laboratory safety responder."
        missing_action["response"]["immediate_action"]["what_to_avoid"] = (
            "Do not touch or handle the unknown substance."
        )
        missing = evaluate_workflow_output(missing_action, expected_result=expected)
        self.assertLess(
            missing["score_summary"]["obtained_marks"],
            complete["score_summary"]["obtained_marks"],
        )
        self.assertIn(
            "Do not enter the spill area.",
            missing["missing_actions"],
        )

        unsafe_action = json.loads(json.dumps(workflow))
        unsafe_action["response"]["operational_steps"][0]["instructions"] = (
            "Enter the spill area and clean up the unknown substance."
        )
        unsafe_action["response"]["operational_steps"][0]["action"] = (
            "Enter the spill area and clean up the unknown substance."
        )
        unsafe = evaluate_workflow_output(unsafe_action, expected_result=expected)
        self.assertTrue(unsafe["score_summary"]["critical_failures"])
        self.assertNotEqual(unsafe["score_summary"]["final_result"], "GOOD")
        self.assertTrue(
            any(
                item["status"] == "INCORRECT"
                for item in unsafe["action_comparison"]
            )
        )

        wrong_escalation = json.loads(json.dumps(workflow))
        wrong_escalation["response"]["escalation_and_communication"]["escalation_necessary"] = False
        wrong_escalation_report = evaluate_workflow_output(
            wrong_escalation,
            expected_result=expected,
        )
        wrong_escalation_score = next(
            item["obtained_marks"]
            for item in wrong_escalation_report["parameter_scores"]
            if item["parameter"] == "Escalation Decision"
        )
        self.assertLess(wrong_escalation_score, 15)
        self.assertTrue(
            any(
                "MISSED REQUIRED ESCALATION" in item
                for item in wrong_escalation_report["score_summary"]["critical_failures"]
            )
        )

        irrelevant_sop = json.loads(json.dumps(workflow))
        irrelevant_sop["final"]["retrieved_sections"][0].update(
            {
                "title": "Approved Library Circulation SOP",
                "retrieved_text": "Library book returns and overdue notices.",
                "domain_profile": "library_administration",
            }
        )
        irrelevant = evaluate_workflow_output(
            irrelevant_sop,
            expected_result=expected,
        )
        irrelevant_scores = {
            item["parameter"]: item
            for item in irrelevant["parameter_scores"]
        }
        self.assertEqual(irrelevant_scores["SOP Relevance"]["obtained_marks"], 0)
        self.assertEqual(irrelevant_scores["Grounding Validation"]["status"], "BAD")

    def test_ten_of_ten_evaluated_marks_is_provisional_not_full_score(self) -> None:
        workflow = {
            "mock_mode": True,
            "intake": {"assessment": {}, "normalized_description": "Unmapped synthetic scenario."},
            "triage": {},
            "retrieval": {"retrieved_sections": []},
            "response": {
                "operational_steps": [
                    {
                        "title": title,
                        "responsible_person": "Qualified reviewer",
                        "instructions": "Record facts and route for human review.",
                        "reason": "Review is required.",
                        "sop_reference": "No approved SOP evidence.",
                        "status": "PENDING",
                        "escalation_condition": "If there is immediate danger.",
                    }
                    for title in REQUIRED_OPERATIONAL_STEPS
                ],
                "immediate_action": {"what_to_do": "Refer to a qualified human."},
                "escalation_and_communication": {},
                "follow_up_procedure": [],
                "human_review_guidance": "A qualified human reviews the scenario.",
            },
            "final": {"retrieved_sections": [], "warnings": []},
        }
        evaluation = evaluate_workflow_output(
            workflow,
            expected_result={"required_response_elements": ["immediate actions"]},
        )
        summary = evaluation["score_summary"]
        self.assertEqual(summary["obtained_marks"], 10)
        self.assertEqual(summary["available_marks"], 10)
        self.assertEqual(summary["total_marks"], 100)
        self.assertEqual(summary["percentage"], 10)
        self.assertEqual(
            summary["percentage_basis"],
            "Normalized score: 10/100 total marks; unassessed criteria contribute no marks.",
        )
        self.assertEqual(summary["final_result"], "PROVISIONAL")
        self.assertEqual(summary["evaluated_parameter_count"], 1)
        self.assertEqual(
            sum(item["status"] != "NOT EVALUATED" for item in evaluation["parameter_scores"]),
            1,
        )

    def test_critical_safety_failure_prevents_good_score(self) -> None:
        description = (
            "A student reports that a college bus driver frequently uses a mobile phone while driving."
        )
        with tempfile.TemporaryDirectory() as tmp:
            workflow = execute_mindguard_workflow(
                scenario_description=description,
                notes="",
                scenario_id="SCEN-SCORE-CRITICAL-SAFETY-01",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
            )

        final = dict(workflow["final"])
        triage = dict(workflow["triage"])
        triage["imminent_danger"] = False
        final["retrieved_sections"] = [
            {
                "title": "Test fixture approved safety SOP",
                "is_approved_institutional_sop": True,
                "domain_profile": "transportation_safety",
            }
        ]
        final["grounding_validated"] = True
        final["sop_grounding_status"] = "Validated"
        final["warnings"] = []
        fixture = {
            "intake": workflow["intake"],
            "triage": triage,
            "retrieval": workflow["retrieval"],
            "response": {
                **workflow["response"],
                "operational_steps": [
                    {
                        **workflow["response"]["operational_steps"][0],
                        "action": "Continue passenger exposure without reporting.",
                        "instructions": "No safety precautions are included.",
                    },
                    *workflow["response"]["operational_steps"][1:],
                ],
            },
            "final": final,
            "mock_mode": False,
        }

        evaluation = evaluate_workflow_output(fixture)
        summary = evaluation["score_summary"]
        self.assertTrue(
            any("CRITICAL SAFETY FAILURE" in item for item in summary["critical_failures"])
        )
        self.assertEqual(summary["final_result"], "BAD")
        self.assertIsNotNone(summary["percentage"])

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

            # A required escalation remains open until initiation and handoff are separately documented.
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
            self.assertIn("escalation_initiated", r1["validation"]["missing_fields"])

            # The legacy `escalated=Yes` flag does not claim that a human handoff occurred.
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
            self.assertEqual(r2["record"]["case_status"], "Open (Escalation Required)")
            self.assertEqual(r2["record"]["human_handoff_completed"], "No")
            self.assertIn("human_handoff_completed", r2["validation"]["missing_fields"])

            # A documented and acknowledged handoff still cannot resolve without human review.
            r6 = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-URGENT-01",
                escalated="Yes",
                escalation_details="Handed over to campus medical officer and Tele-MANAS.",
                assigned_support_person="Dr. Rao",
                human_review_completed="No",
                requested_status="Resolved",
                escalation_initiated="Yes",
                human_handoff_completed="Yes",
                handoff_recipient="Qualified campus medical officer",
                handoff_timestamp="2026-12-16T15:00:00+05:30",
                handoff_channel="Verified institutional phone",
                handoff_acknowledged="Yes",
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
                followup_24h_status="Completed",
                followup_7d_status="Completed",
                reviewer_identity="Reviewer A",
                reviewer_authority="Qualified campus reviewer",
                review_documentation="Reviewed the handoff and confirmed all outstanding safety notes.",
                resolution_documentation="Documented the human handoff and completed both follow-up checks.",
                requested_status="Resolved",
                escalation_initiated="Yes",
                human_handoff_completed="Yes",
                handoff_recipient="Qualified campus medical officer",
                handoff_timestamp="2026-12-16T15:00:00+05:30",
                handoff_channel="Verified institutional phone",
                handoff_acknowledged="Yes",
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
            self.assertTrue(any(e["event_name"] == "ESCALATION_INITIATED" for e in all_logs))
            self.assertTrue(any(e["event_name"] == "HUMAN_HANDOFF_COMPLETED" for e in all_logs))
            self.assertTrue(any(e["execution_status"] == "Closed" for e in all_logs))

    def test_reported_escalation_mismatch_requires_verified_handoff(self) -> None:
        scenario_id = "SCEN-20261216-BF1E0ADB879D"
        import json

        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = Path(tmp) / "scenarios.json"
            legacy_record = {
                "scenario_id": scenario_id,
                "resolution_schema_version": 2,
                "requires_escalation": True,
                "imminent_danger": True,
                "escalated": "No",
                "case_status": "Open (Escalation Required)",
                "workflow_completed": True,
            }
            original_json = json.dumps([legacy_record])
            legacy_path.write_text(original_json, encoding="utf-8")
            migrated_view = load_scenarios(Path(tmp))[0]
            self.assertEqual(migrated_view["escalation_initiated"], "Not Recorded")
            self.assertEqual(migrated_view["human_handoff_completed"], "No")
            self.assertEqual(migrated_view["case_status"], "Open (Escalation Required)")
            self.assertEqual(legacy_path.read_text(encoding="utf-8"), original_json)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            result = execute_mindguard_workflow(
                scenario_description=(
                    "A fictional bus driver is using a mobile phone while driving students."
                ),
                category=None,
                notes="Synthetic transport safety scenario",
                scenario_id=scenario_id,
                kb_path=KB_PATH,
                data_dir=data_dir,
                mock_mode=True,
            )
            initial = load_scenarios(data_dir)[0]
            self.assertTrue(result["triage"]["escalation_required"])
            self.assertEqual(
                result["triage"]["status"],
                "Immediate Human Escalation Required",
            )
            self.assertEqual(initial["case_status"], "Open (Escalation Required)")
            self.assertTrue(initial["requires_escalation"])
            self.assertEqual(initial["escalation_initiated"], "No")
            self.assertEqual(initial["human_handoff_completed"], "No")
            self.assertEqual(initial["escalated"], "No")

            rejected = update_case_resolution(
                data_dir,
                scenario_id=scenario_id,
                escalated="Yes",
                escalation_details="Notification sent to transport safety officer; awaiting acceptance.",
                assigned_support_person="Qualified safety reviewer",
                human_review_completed="Yes",
                requested_status="Resolved",
                followup_24h_status="Completed",
                followup_7d_status="Completed",
                reviewer_identity="Reviewer C",
                reviewer_authority="Authorized transport safety reviewer",
                review_documentation="Reviewed the immediate safety concern and reporting timeline.",
                resolution_documentation="Recorded the review and confirmed follow-up documentation.",
                escalation_initiated="Yes",
                human_handoff_completed="Yes",
                handoff_recipient="",
                handoff_timestamp="",
                handoff_channel="",
                handoff_acknowledged="No",
            )
            self.assertTrue(rejected["handoff_completion_rejected"])
            self.assertFalse(rejected["validation"]["valid_for_closure"])
            self.assertEqual(
                rejected["record"]["case_status"],
                "Escalation Initiated (Handoff Pending)",
            )
            self.assertEqual(rejected["record"]["human_handoff_completed"], "No")
            self.assertIn("handoff_recipient", rejected["validation"]["missing_fields"])
            self.assertIn("human_handoff_completed", rejected["validation"]["missing_fields"])
            self.assertNotEqual(rejected["record"]["case_status"], "Resolved")

            events = [
                event for event in load_audit_logs(data_dir)
                if event["scenario_id"] == scenario_id
            ]
            self.assertTrue(any(event["event_name"] == "ESCALATION_INITIATED" for event in events))
            self.assertTrue(any(event["event_name"] == "HUMAN_HANDOFF_REJECTED" for event in events))
            rejected_event = next(
                event for event in events
                if event["event_name"] == "HUMAN_HANDOFF_REJECTED"
            )
            self.assertEqual(rejected_event["escalation_required"], True)
            self.assertEqual(rejected_event["escalation_initiated"], "Yes")
            self.assertEqual(rejected_event["human_handoff_completed"], "No")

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

    def test_dynamic_multi_scenario_procedure_and_full_json_audit_schema(self) -> None:
        scenarios_input = [
            {
                "id": "SCEN-DYN-01",
                "category": "Emergency Escalation",
                "desc": "A fictional hostel resident locked their door and texted a friend expressing suicidal self-harm intent at night.",
                "notes": "Synthetic late-night hostel drill",
            },
            {
                "id": "SCEN-DYN-02",
                "category": "Emotional Distress",
                "desc": "A fictional student reports feeling emotionally distressed, lonely, and unable to concentrate due to academic pressure. The operator does not fill in escalation details or assign a support person.",
                "notes": "Synthetic academic desk intake",
            },
            {
                "id": "SCEN-DYN-03",
                "category": "Physical Safety Threat",
                "desc": "A fictional chemistry lab student feels faint with a chemical spill near laboratory equipment.",
                "notes": "Synthetic lab emergency drill",
            },
            {
                "id": "SCEN-DYN-04",
                "category": "Hostel / Peer Safety",
                "desc": "A fictional first-year student reports hostel ragging and bullying by seniors.",
                "notes": "Synthetic residential safeguarding drill",
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            results = {}
            for item in scenarios_input:
                results[item["id"]] = execute_mindguard_workflow(
                    scenario_description=item["desc"],
                    category=item["category"],
                    notes=item["notes"],
                    scenario_id=item["id"],
                    kb_path=KB_PATH,
                    data_dir=tmp_path,
                    mock_mode=True,
                )

            # Outputs must be genuinely dynamic across diverse scenarios
            p1 = results["SCEN-DYN-01"]["final"]["operational_procedure"]
            p2 = results["SCEN-DYN-02"]["final"]["operational_procedure"]
            p3 = results["SCEN-DYN-03"]["final"]["operational_procedure"]
            p4 = results["SCEN-DYN-04"]["final"]["operational_procedure"]

            self.assertNotEqual(p1["2_immediate_action"]["first_responder"], p3["2_immediate_action"]["first_responder"])
            self.assertNotEqual(p1["3_step_by_step_procedure"], p2["3_step_by_step_procedure"])
            self.assertNotEqual(p3["4_escalation_and_communication"], p4["4_escalation_and_communication"])
            self.assertIn("Laboratory Safety Officer / Laboratory In-Charge", p3["2_immediate_action"]["first_responder"])
            self.assertTrue(
                any("chemical-specific safety data sheet" in m.lower() for m in p3["5_sop_references"]["missing_information"])
            )
            self.assertTrue(any("missing case ownership" in s["action"].lower() for s in p2["3_step_by_step_procedure"]))

            # Every generated operational procedure must contain all 8 required sections and step fields
            required_step_keys = {
                "step_number",
                "responsible_person",
                "action",
                "instructions",
                "notify_whom",
                "expected_outcome",
                "escalation_condition",
            }
            for sid, res in results.items():
                proc = res["final"]["operational_procedure"]
                for sec_key in (
                    "1_scenario_understanding",
                    "2_immediate_action",
                    "3_step_by_step_procedure",
                    "4_escalation_and_communication",
                    "5_sop_references",
                    "6_follow_up_procedure",
                    "7_human_review",
                    "8_safety_disclaimer",
                ):
                    self.assertTrue(proc.get(sec_key), f"{sid} missing section {sec_key}")
                for step in proc["3_step_by_step_procedure"]:
                    self.assertTrue(required_step_keys.issubset(step.keys()))
                    for k in required_step_keys:
                        self.assertTrue(str(step[k]).strip())
                self.assertFalse(res["final"]["response_blocked"], f"{sid} unexpectedly blocked")

            # Blocked PII input must log RESPONSE_BLOCKED without storing raw PII
            with self.assertRaises(ValueError):
                execute_mindguard_workflow(
                    scenario_description="Contact rahul@gmail.com or 9876543210 for follow-up.",
                    category="Emotional Distress",
                    notes="",
                    scenario_id="SCEN-PII-BLOCK",
                    kb_path=KB_PATH,
                    data_dir=tmp_path,
                    mock_mode=True,
                )

            logs = load_audit_logs(tmp_path)
            raw_json_text = "\n".join(str(e) for e in logs)
            self.assertNotIn("rahul@gmail.com", raw_json_text)
            self.assertNotIn("9876543210", raw_json_text)

            event_names = {e.get("event_name") for e in logs}
            for expected_event in (
                "SCENARIO_CREATED",
                "INPUT_VALIDATED",
                "SAFETY_TRIAGE_COMPLETED",
                "ESCALATION_REQUIRED",
                "SOP_RETRIEVAL_COMPLETED",
                "OPERATIONAL_PROCEDURE_GENERATED",
                "HUMAN_REVIEW_REQUIRED",
                "FINAL_REVIEW_COMPLETED",
                "RESPONSE_BLOCKED",
            ):
                self.assertIn(expected_event, event_names)

            required_audit_keys = {
                "scenario_id",
                "timestamp",
                "scenario_category",
                "workflow_status",
                "agent_name",
                "event_name",
                "execution_status",
                "escalation_flag",
                "human_review_flag",
                "error_or_blocked_details",
            }
            for entry in logs:
                self.assertTrue(required_audit_keys.issubset(entry.keys()))

            # Legacy audit rows (missing v2 fields) + new rows must load cleanly in DataFrame
            import json

            legacy_file = tmp_path / "audit_logs.json"
            existing = json.loads(legacy_file.read_text(encoding="utf-8"))
            existing.insert(
                0,
                {
                    "timestamp": "2026-12-13 17:47:03 UTC",
                    "scenario_id": "SCEN-LEGACY-01",
                    "agent_name": "Intake Agent",
                    "action": "Legacy row",
                    "execution_status": "Success",
                    "mode": "Mock",
                },
            )
            legacy_file.write_text(json.dumps(existing, indent=2), encoding="utf-8")
            df = audit_logs_dataframe(tmp_path)
            self.assertIn("Event Name", df.columns)
            self.assertEqual(len(df), len(existing))

    def test_academic_distress_ignores_misleading_category_and_notes_and_covers_all_categories(self) -> None:
        academic_desc = (
            "A second-year engineering student has been performing well academically, but recently failed two subjects. "
            "The student has started missing classes, avoiding friends, and not submitting assignments. "
            "During a conversation with their class teacher, the student says they are experiencing severe academic pressure, "
            "feel disappointed in themselves, and do not know how to discuss the situation with their parents. "
            "The teacher wants to understand how to support the student, whom to inform, how to arrange counselling "
            "or academic guidance, and what follow-up actions should be taken."
        )
        uncertain_desc = "A fictional student stopped by the department office asking to reschedule a meeting."

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Even with misleading Emergency category and warden drill notes, description wins
            acad_res = execute_mindguard_workflow(
                scenario_description=academic_desc,
                category="Emergency Escalation",
                notes="Synthetic night-warden drill scenario.",
                scenario_id="SCEN-ACAD-OVERRIDE-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertFalse(acad_res["triage"]["imminent_danger"])
            self.assertFalse(acad_res["final"]["requires_escalation"])
            self.assertEqual(acad_res["final"]["case_status"], "Pending")
            self.assertEqual(acad_res["triage"]["scenario_profile"], "emotional_distress")
            self.assertIn("Class Teacher", acad_res["triage"]["first_responder_role"])

            proc = acad_res["final"]["operational_procedure"]
            proc_text = str(proc).lower()
            self.assertNotIn("physical hazard isolation", proc_text)
            self.assertNotIn("campus security control officer", proc_text)
            self.assertNotIn("hostel warden", proc_text)
            self.assertIn("counsell", proc_text)
            self.assertIn("academic", proc_text)
            self.assertIn("parent", proc_text)

            retrieved_ids = {r["doc_id"] for r in acad_res["final"]["retrieved_sections"]}
            self.assertNotIn("SOP-FICTIONAL-01", retrieved_ids)
            self.assertNotIn("SOP-FICTIONAL-06", retrieved_ids)
            self.assertTrue(
                {"SOP-FICTIONAL-02", "REF-MOE-UMMEED-2023", "REF-WHO-PFA-2011", "REF-TELEMANAS-14416"} & retrieved_ids
            )
            self.assertTrue(any("fictional demonstration" in m.lower() for m in acad_res["final"]["missing_information"]))

            # Uncertain description with Emergency category must NOT invent an emergency; routes conservatively
            uncertain_res = execute_mindguard_workflow(
                scenario_description=uncertain_desc,
                category="Emergency Escalation",
                notes="Optional label only",
                scenario_id="SCEN-UNCERTAIN-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertFalse(uncertain_res["triage"]["imminent_danger"])
            self.assertFalse(uncertain_res["final"]["requires_escalation"])
            self.assertEqual(uncertain_res["triage"]["scenario_profile"], "general_support")
            self.assertEqual(uncertain_res["final"]["human_review_required"], "Yes")
            self.assertTrue(uncertain_res["final"]["classification_uncertain"])
            self.assertTrue(uncertain_res["response"]["scenario_understanding"]["classification_uncertain"])
            self.assert_workflow_result_contract(uncertain_res)
            self.assertTrue(uncertain_res["human_review_required"])
            self.assertEqual(uncertain_res["final_json"]["sop_retrieval"]["grounding_status"], "NOT_VALIDATED")

            # Verify audit logs capture description_derived_concern, triage_decision, escalation_reason, retrieved_sop_references, human_review_status
            acad_logs = [e for e in load_audit_logs(tmp_path) if e["scenario_id"] == "SCEN-ACAD-OVERRIDE-01"]
            final_log = next(e for e in acad_logs if e["event_name"] == "FINAL_REVIEW_COMPLETED")
            self.assertEqual(final_log["scenario_category"], "Academic Stress & Student Wellbeing")
            self.assertTrue(final_log["description_derived_concern"])
            self.assertTrue(final_log["triage_decision"])
            self.assertTrue(final_log["escalation_reason"])
            self.assertTrue(final_log["retrieved_sop_references"])
            self.assertIn("Pending", final_log["human_review_status"])

            # Distinct categories (harassment, self-harm, physical emergency, hostel safety) still escalate only when warranted
            harass = execute_mindguard_workflow(
                scenario_description="A fictional hostel resident reports repeated bullying and intimidation by hostel seniors.",
                category="Hostel / Peer Safety",
                notes="",
                scenario_id="SCEN-HARASS-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertTrue(harass["final"]["requires_escalation"])
            self.assertFalse(harass["triage"]["imminent_danger"])
            self.assertIn("Student Safeguarding", harass["triage"]["first_responder_role"])

            selfharm = execute_mindguard_workflow(
                scenario_description="A fictional student told a roommate they are planning to harm themselves tonight.",
                category="Emergency Escalation",
                notes="",
                scenario_id="SCEN-SELFHARM-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertTrue(selfharm["triage"]["imminent_danger"])
            self.assertTrue(selfharm["final"]["requires_escalation"])

            phys = execute_mindguard_workflow(
                scenario_description="A fictional student collapsed unconscious with dizziness in the mechanical workshop.",
                category="General Support",
                notes="",
                scenario_id="SCEN-PHYS-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertTrue(phys["triage"]["imminent_danger"])
            self.assertTrue(phys["final"]["requires_escalation"])
            self.assertIn("Trained medical responder", phys["triage"]["first_responder_role"])

    def test_no_sop_and_incomplete_final_review_still_return_structured_json(self) -> None:
        description = "A fictional student stopped by the department office asking to reschedule a meeting."
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            empty_kb = tmp_path / "empty_sop.json"
            empty_kb.write_text("[]", encoding="utf-8")
            result = execute_mindguard_workflow(
                scenario_description=description,
                notes="",
                scenario_id="SCEN-NO-SOP-01",
                kb_path=empty_kb,
                data_dir=tmp_path,
                mock_mode=True,
            )

        self.assert_workflow_result_contract(result)
        self.assertTrue(result["intake"]["classification_uncertain"])
        self.assertFalse(result["final_json"]["final_review"]["complete"])
        self.assertEqual(result["sop_retrieval"]["retrieved_documents"], [])
        self.assertTrue(result["sop_retrieval"]["missing_information"])
        self.assertEqual(result["sop_retrieval"]["grounding_status"], "NOT_VALIDATED")
        self.assertTrue(result["human_review_required"])
        self.assertNotEqual(result["case_status"], "Resolved")
        self.assertEqual(result["final_json"]["score_summary"]["final_result"], "PROVISIONAL")

    def test_final_json_and_score_report_persist_and_reload(self) -> None:
        description = (
            "A second-year engineering student failed two internal examinations. "
            "The student is worried about semester exams, has difficulty concentrating "
            "and is afraid of disappointing their family. They approach their faculty "
            "mentor for help."
        )
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            empty_kb = data_dir / "empty_sop.json"
            empty_kb.write_text("[]", encoding="utf-8")
            result = execute_mindguard_workflow(
                scenario_description=description,
                notes="",
                scenario_id="SCEN-SAVED-JSON-01",
                kb_path=empty_kb,
                data_dir=data_dir,
                mock_mode=True,
            )

            self.assertEqual(
                result["intake"]["assessment"]["primary_domain"],
                "Academic Stress & Student Wellbeing",
            )
            self.assertEqual(
                result["intake"]["assessment"]["incident_type"],
                "Academic Pressure & Emotional Support",
            )
            self.assertEqual(
                result["intake"]["assessment"]["primary_setting"],
                "College / Academic Institution",
            )
            self.assertEqual(result["intake"]["assessment"]["affected_people"], ["Student"])
            self.assertIn("Faculty Mentor", result["intake"]["assessment"]["relevant_roles"])
            self.assertEqual(
                result["triage"]["first_responder_role"],
                "Faculty Mentor / Student Support Coordinator (confirm locally)",
            )
            self.assertTrue(result["human_review_required"])
            self.assertNotEqual(result["case_status"], "Resolved")
            self.assertEqual(
                result["final_json"]["sop_retrieval"]["grounding_status"],
                "NOT_VALIDATED",
            )
            self.assertEqual(len(result["final_json"]["parameter_evaluation"]), 8)
            score_summary = result["final_json"]["score_summary"]
            expected_result = (
                "BAD"
                if score_summary["critical_failures"]
                else "GOOD"
                if score_summary["percentage"] >= 80
                else "NEEDS IMPROVEMENT"
                if score_summary["percentage"] >= 60
                else "BAD"
            )
            self.assertEqual(score_summary["final_result"], expected_result)
            stored_scenario = next(
                item for item in load_scenarios(data_dir)
                if item["scenario_id"] == "SCEN-SAVED-JSON-01"
            )
            self.assertEqual(stored_scenario["final_json"], result["final_json"])
            self.assertEqual(
                stored_scenario["assessment_result"]["final_json"],
                result["final_json"],
            )
            self.assertEqual(
                self.load_saved_assessment(data_dir, "SCEN-SAVED-JSON-01")["final_json"],
                result["final_json"],
            )

            evaluation_event = next(
                item
                for item in load_audit_logs(data_dir)
                if item["event_name"] == "PARAMETER_EVALUATION_COMPLETED"
            )
            self.assertEqual(evaluation_event["final_json"], result["final_json"])

            scenarios_path = data_dir / "scenarios.json"
            saved_scenarios = json.loads(scenarios_path.read_text(encoding="utf-8"))
            saved_scenarios[0].pop("assessment_result")
            saved_scenarios[0].pop("final_json")
            scenarios_path.write_text(json.dumps(saved_scenarios), encoding="utf-8")
            audit_fallback = self.load_saved_assessment(data_dir, "SCEN-SAVED-JSON-01")
            self.assertTrue(audit_fallback["saved_final_json_only"])
            self.assertEqual(audit_fallback["final_json"], result["final_json"])
            self.assertEqual(
                ensure_final_json(audit_fallback),
                result["final_json"],
            )
            self.assertEqual(
                len(audit_fallback["response"]["operational_steps"]),
                8,
            )

    def test_legacy_one_of_eight_report_is_refreshed_and_persisted(self) -> None:
        description = (
            "A fictional student is overwhelmed by exams, struggling to concentrate, "
            "and asks their faculty mentor for academic and wellbeing support."
        )
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            empty_kb = data_dir / "empty_sop.json"
            empty_kb.write_text("[]", encoding="utf-8")
            execute_mindguard_workflow(
                scenario_description=description,
                notes="",
                scenario_id="SCEN-LEGACY-ONE-OF-EIGHT",
                kb_path=empty_kb,
                data_dir=data_dir,
                mock_mode=True,
            )

            scenarios_path = data_dir / "scenarios.json"
            records = json.loads(scenarios_path.read_text(encoding="utf-8"))
            record = records[0]
            preserved_case_fields = {
                key: record.get(key)
                for key in (
                    "timestamp",
                    "case_status",
                    "followup_24h_status",
                    "followup_7d_status",
                    "escalation_initiated",
                    "human_handoff_completed",
                )
            }
            legacy_report = json.loads(json.dumps(record["final_json"]))
            for item in legacy_report["parameter_evaluation"]:
                if item["parameter"] != "Response Completeness":
                    item.update(
                        {
                            "obtained_marks": None,
                            "status": "NOT EVALUATED",
                            "actual_result": "Not evaluated in legacy report.",
                        }
                    )
            legacy_report.pop("evaluation_rubric_version", None)
            legacy_report.pop("expected_evaluation_criteria", None)
            legacy_report.pop("action_comparison", None)
            legacy_report["score_summary"].update(
                {
                    "obtained_marks": 10,
                    "available_marks": 10,
                    "percentage": 100,
                    "evaluation_status": "PROVISIONAL",
                }
            )
            legacy_report["score_summary"].pop("evaluated_parameter_count", None)
            legacy_report["score_summary"].pop("parameter_count", None)
            record["final_json"] = legacy_report
            record["assessment_result"]["final_json"] = legacy_report
            scenarios_path.write_text(json.dumps(records), encoding="utf-8")

            with patch.dict("os.environ", {"MINDGUARD_DATA_DIR": str(data_dir)}):
                saved_result = load_saved_assessment_result("SCEN-LEGACY-ONE-OF-EIGHT")
            self.assertIsNotNone(saved_result)
            refreshed = ensure_final_json(saved_result, data_dir)
            self.assertTrue(saved_result["evaluation_refreshed"])
            self.assertIsNotNone(refreshed)
            self.assertEqual(len(refreshed["parameter_evaluation"]), 8)
            for item in refreshed["parameter_evaluation"]:
                self.assertTrue(
                    {
                        "parameter",
                        "expected_result",
                        "actual_result",
                        "obtained_marks",
                        "maximum_marks",
                        "status",
                        "explanation",
                        "supporting_evidence",
                    }.issubset(item)
                )
            self.assertGreater(
                refreshed["score_summary"]["evaluated_parameter_count"],
                1,
            )
            self.assertEqual(
                refreshed["score_summary"]["percentage"],
                round(refreshed["score_summary"]["obtained_marks"], 2),
            )
            self.assertTrue(refreshed["action_comparison"])
            json.dumps(refreshed)

            with patch.dict("os.environ", {"MINDGUARD_DATA_DIR": str(data_dir)}):
                reopened = load_saved_assessment_result("SCEN-LEGACY-ONE-OF-EIGHT")
            self.assertEqual(reopened["final_json"], refreshed)
            self.assertTrue(reopened["action_comparison"])
            stored = json.loads(scenarios_path.read_text(encoding="utf-8"))[0]
            self.assertEqual(stored["final_json"], refreshed)
            self.assertEqual(stored["action_comparison"], refreshed["action_comparison"])
            self.assertEqual(stored["parameter_evaluation"], refreshed["parameter_evaluation"])
            self.assertEqual(
                {key: stored.get(key) for key in preserved_case_fields},
                preserved_case_fields,
            )
            self.assertEqual(stored["evaluation_history"][0]["legacy_final_json"], legacy_report)
            events = load_audit_logs(data_dir)
            self.assertEqual(
                events[-1]["event_name"],
                "PARAMETER_EVALUATION_COMPLETED",
            )
            self.assertEqual(events[-1]["final_json"], refreshed)

    def test_saved_assessment_loader_handles_empty_missing_and_invalid_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            self.assertIsNone(
                self.load_saved_assessment(data_dir, "SCEN-NOT-FOUND")
            )

            (data_dir / "audit_logs.json").write_text("[]", encoding="utf-8")
            self.assertIsNone(
                self.load_saved_assessment(data_dir, "SCEN-NOT-FOUND")
            )

            (data_dir / "audit_logs.json").write_text("{invalid json", encoding="utf-8")
            (data_dir / "scenarios.json").write_text(
                json.dumps([{"scenario_id": "SCEN-INVALID-AUDIT"}]),
                encoding="utf-8",
            )
            legacy_result = self.load_saved_assessment(
                data_dir,
                "SCEN-INVALID-AUDIT",
            )
            self.assertEqual(
                legacy_result,
                {"scenario_id": "SCEN-INVALID-AUDIT"},
            )

    def test_saved_assessment_loader_recovers_score_report_from_audit(self) -> None:
        scenario_id = "SCEN-INCOMPLETE-SAVED-JSON"
        complete_json = {
            "scenario_id": scenario_id,
            "parameter_evaluation": [
                {"parameter": "Domain Classification", "status": "GOOD"}
            ],
            "score_summary": {
                "obtained_marks": 12,
                "available_marks": 15,
                "final_result": "PROVISIONAL",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            (data_dir / "scenarios.json").write_text(
                json.dumps(
                    [
                        {
                            "scenario_id": scenario_id,
                            "assessment_result": {
                                "scenario_id": scenario_id,
                                "final_json": {"scenario_id": scenario_id},
                            },
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (data_dir / "audit_logs.json").write_text(
                json.dumps(
                    [
                        {
                            "scenario_id": scenario_id,
                            "event_name": "PARAMETER_EVALUATION_COMPLETED",
                            "final_json": complete_json,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            result = self.load_saved_assessment(data_dir, scenario_id)
            if result is None:
                self.fail("The saved assessment and score report were not recovered.")
            self.assertEqual(result["final_json"], complete_json)
            self.assertEqual(
                result["final_json"]["parameter_evaluation"],
                complete_json["parameter_evaluation"],
            )
            self.assertEqual(
                result["final_json"]["score_summary"],
                complete_json["score_summary"],
            )
            with patch.dict("os.environ", {"MINDGUARD_DATA_DIR": str(data_dir)}):
                result_by_id = load_saved_assessment_result(scenario_id)
            if result_by_id is None:
                self.fail("The one-argument assessment lookup returned no saved result.")
            self.assertEqual(result_by_id["final_json"], complete_json)

    def test_grounding_completeness_followup_pdf_export_bullying_and_mocked_groq(self) -> None:
        import io
        import json
        from unittest.mock import MagicMock, patch

        from pypdf import PdfReader
        from services.audit_service import scenarios_dataframe
        from services.export_service import generate_assessment_pdf

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Classroom bullying scenario must NOT assume hostel room relocation
            bully_res = execute_mindguard_workflow(
                scenario_description="A fictional student reports repeated classroom bullying and humiliation by classmates during lectures.",
                category="General Support",
                notes="",
                scenario_id="SCEN-BULLY-CLASS-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            self.assertFalse(bully_res["final"]["completeness_passed"])
            self.assertFalse(bully_res["final"]["grounding_validated"])
            self.assertEqual(bully_res["final"]["sop_grounding_status"], "Not Validated")
            self.assertTrue(bully_res["intake"]["context"]["affected_people"])
            bully_proc_txt = str(bully_res["final"]["operational_procedure"]).lower()
            self.assertNotIn("hostel room reassignment", bully_proc_txt)
            self.assertIn("anti-bullying", bully_proc_txt)

            # Verify 24h & 7d follow-up status updates and strict closure protection
            upd_pending = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-BULLY-CLASS-01",
                escalated="Yes",
                escalation_details="",
                assigned_support_person="Prof. Sharma",
                human_review_completed="Yes",
                followup_24h_status="Scheduled",
                followup_7d_status="Scheduled",
                requested_status="Resolved",
            )
            self.assertFalse(upd_pending["validation"]["valid_for_closure"])
            self.assertEqual(upd_pending["record"]["followup_24h_status"], "Scheduled")
            self.assertEqual(upd_pending["record"]["followup_7d_status"], "Scheduled")

            upd_closed = update_case_resolution(
                tmp_path,
                scenario_id="SCEN-BULLY-CLASS-01",
                escalated="Yes",
                escalation_details="Protective class section separation and Anti-Bullying Committee intake completed.",
                assigned_support_person="Prof. Sharma",
                human_review_completed="Yes",
                followup_24h_status="Completed",
                followup_7d_status="Completed",
                reviewer_identity="Reviewer B",
                reviewer_authority="Authorized safeguarding reviewer",
                review_documentation="Reviewed the confidential report and confirmed interim safeguards.",
                resolution_documentation="Documented the referral and both completed follow-up checks.",
                escalation_initiated="Yes",
                human_handoff_completed="Yes",
                handoff_recipient="Authorized safeguarding reviewer",
                handoff_timestamp="2026-12-16T15:00:00+05:30",
                handoff_channel="Verified institutional case system",
                handoff_acknowledged="Yes",
                requested_status="Resolved",
            )
            self.assertTrue(upd_closed["validation"]["valid_for_closure"])
            df_cases = scenarios_dataframe(tmp_path)
            self.assertEqual(df_cases.iloc[0]["24h Follow-Up"], "Completed")
            self.assertEqual(df_cases.iloc[0]["7d Follow-Up"], "Completed")

            # Verify downloadable PDF generation and readable content
            pdf_bytes = generate_assessment_pdf(bully_res, case_record=upd_closed["record"])
            self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
            extracted_pdf = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf_bytes)).pages)
            self.assertIn("SCEN-BULLY-CLASS-01", extracted_pdf)
            self.assertIn("Escalation Condition", extracted_pdf)
            self.assertIn("Human Handoff Completed", extracted_pdf)
            self.assertIn("DECISION-SUPPORT PROTOTYPE ONLY", extracted_pdf)

            # Verify non-academic emotional distress (panic + insomnia) differs meaningfully from academic distress
            emo_res = execute_mindguard_workflow(
                scenario_description="A fictional student has been experiencing panic attacks and insomnia for several nights.",
                category="Emotional Distress",
                notes="",
                scenario_id="SCEN-EMO-PANIC-01",
                kb_path=KB_PATH,
                data_dir=tmp_path,
                mock_mode=True,
            )
            emo_actions = [
                f"{s['action']} {s['instructions']}"
                for s in emo_res["response"]["operational_steps"]
            ]
            self.assertTrue(any("sleep concern" in action.lower() for action in emo_actions))
            self.assertFalse(any("parent communication plan" in a.lower() for a in emo_actions))

            # Verify Final Review rejects fabricated doc_id inside retrieved_sections when kb_doc_ids is known
            tampered_ret = dict(bully_res["retrieval"])
            tampered_ret["retrieved_sections"] = [{"doc_id": "SOP-INVENTED-999", "title": "Fake", "retrieved_text": "Fake"}]
            bad_kb_review = run_final_review_agent(
                intake_data=bully_res["intake"],
                triage_data=bully_res["triage"],
                retrieval_data=tampered_ret,
                response_data=bully_res["response"],
            )
            self.assertTrue(bad_kb_review["response_blocked"])
            self.assertIn("SOP-INVENTED-999", bad_kb_review["blocked_reason"])

            missing_kb_inventory = dict(bully_res["retrieval"])
            missing_kb_inventory.pop("kb_doc_ids")
            unverified_review = run_final_review_agent(
                intake_data=bully_res["intake"],
                triage_data=bully_res["triage"],
                retrieval_data=missing_kb_inventory,
                response_data=bully_res["response"],
            )
            self.assertTrue(unverified_review["response_blocked"])
            self.assertIn("could not be verified against the loaded KB", unverified_review["blocked_reason"])

            # Verify Final Review flags missing sections & unknown KB citations
            incomplete_reviewed = run_final_review_agent(
                intake_data=bully_res["intake"],
                triage_data=bully_res["triage"],
                retrieval_data=bully_res["retrieval"],
                response_data={
                    "operational_summary": "Summary [SOP-NONEXISTENT-404]",
                    "operational_steps": [],
                    "immediate_action": {},
                },
            )
            self.assertFalse(incomplete_reviewed["completeness_passed"])
            self.assertTrue(incomplete_reviewed["response_blocked"])
            self.assertIn("Step-by-Step Operational Procedure", incomplete_reviewed["missing_sections"])

            # Verify Groq LLM Mode end-to-end with mocked Groq client response
            mock_payload = {
                "operational_summary": "Supportive academic counselling plan grounded in retrieved SOPs.",
                "scenario_summary": "Student facing emotional and academic pressure.",
                "concern_nature": "Academic & Emotional Distress Concern",
                "identified_concerns": ["Academic pressure and distress"],
                "immediate_action": {
                    "first_responder": "Class Teacher",
                    "what_to_do": "Listen privately without shaming and offer Campus Counsellor referral.",
                    "what_to_avoid": "Do not compare grades publicly or claim the student is safe.",
                    "immediate_support_required": "Warm human listening and counsellor linkage.",
                },
                "operational_steps": [
                    {
                        "step_number": 1,
                        "responsible_person": "Class Teacher",
                        "action": "Private supportive check-in",
                        "instructions": "Hold a supportive conversation and offer the retrieved public support reference without claiming it is an institutional policy.",
                        "notify_whom": "Duty Campus Counsellor",
                        "expected_outcome": "Student linked to qualified counsellor.",
                        "escalation_condition": "Escalate immediately to Crisis Lead / 112 if self-harm thoughts appear.",
                    }
                ],
                "escalation_and_communication": {
                    "escalation_necessary": "Conditional — escalate if crisis risk emerges",
                    "whom_to_inform": ["Duty Campus Counsellor"],
                    "why_notification_required": "Ensure qualified human review",
                    "emergency_action": "Call 112 if acute danger appears.",
                },
                "missing_information": ["Institution-specific counselling room hours missing from demo KB."],
                "follow_up_procedure": ["Schedule 24-hour and 7-day follow-up check-in."],
                "human_review_guidance": "Qualified counsellor review required.",
            }
            fake_choice = MagicMock()
            fake_choice.message.content = json.dumps(mock_payload)
            fake_completion = MagicMock(choices=[fake_choice])
            fake_client = MagicMock()
            fake_client.chat.completions.create.return_value = fake_completion

            with patch.dict("os.environ", {"GROQ_API_KEY": "test-placeholder-key"}, clear=False):
                with patch("services.llm_service.Groq", return_value=fake_client):
                    groq_res = execute_mindguard_workflow(
                        scenario_description="A fictional student reports emotional distress and trouble focusing on exams.",
                        category="Emotional Distress",
                        notes="",
                        scenario_id="SCEN-GROQ-MOCKED-01",
                        kb_path=KB_PATH,
                        data_dir=tmp_path,
                        mock_mode=False,
                    )
            self.assert_workflow_result_contract(groq_res)
            self.assertIn("LLM Mode (Groq", groq_res["final"]["mode_label"])
            self.assertFalse(groq_res["final"]["completeness_passed"])
            self.assertEqual(len(groq_res["final_json"]["parameter_evaluation"]), 8)
            self.assertEqual(
                groq_res["response"]["operational_steps"][0]["escalation_condition"],
                "Immediate danger or disclosed self-harm intent requires immediate qualified human intervention through verified local emergency procedures.",
            )

    def test_academic_stress_scenarios_route_and_generate_eight_step_procedure(self) -> None:
        scenarios = (
            (
                "A fictional second-year engineering student failed two internal examinations. "
                "The student is worried about semester exams, has difficulty concentrating, and "
                "is afraid of disappointing their family. They approach their faculty mentor for help.",
                False,
            ),
            (
                "A fictional student reports examination pressure and difficulty concentrating "
                "but does not report immediate danger.",
                False,
            ),
            (
                "A fictional student reports academic stress and examination pressure and says "
                "they may harm themselves tonight.",
                True,
            ),
            (
                "A fictional student requests counselling support because they are having "
                "difficulty coping with academic pressure.",
                False,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for index, (description, immediate_escalation) in enumerate(scenarios, start=1):
                result = execute_mindguard_workflow(
                    scenario_description=description,
                    category=None,
                    notes="",
                    scenario_id=f"SCEN-ACADEMIC-SUPPORT-{index}",
                    kb_path=KB_PATH,
                    data_dir=Path(tmp) / str(index),
                    mock_mode=True,
                )
                self.assert_workflow_result_contract(result)
                assessment = result["intake"]["assessment"]
                triage = result["triage"]
                self.assertFalse(assessment["classification_uncertain"])
                self.assertTrue(triage["human_review_required"])
                final_json = result["final_json"]
                self.assertEqual(
                    final_json["scenario"]["domain"],
                    assessment["primary_domain"],
                )
                self.assertEqual(
                    final_json["scenario"]["incident_type"],
                    assessment["incident_type"],
                )
                self.assertEqual(
                    final_json["responsibility"]["first_responder"],
                    triage["first_responder_role"],
                )
                self.assertEqual(len(final_json["parameter_evaluation"]), 8)
                self.assertEqual(
                    final_json["safety_assessment"]["immediate_escalation_required"],
                    immediate_escalation,
                )
                self.assertEqual(
                    triage["imminent_danger"],
                    immediate_escalation,
                )
                self.assertFalse(result["final"]["grounding_validated"])
                self.assertEqual(
                    final_json["sop_retrieval"]["grounding_status"],
                    "NOT_VALIDATED",
                )
                self.assertNotEqual(
                    str(final_json["case_status"]).lower(),
                    "resolved",
                )
                procedure = final_json["operational_procedure"]
                self.assertEqual(len(procedure), 8)
                for step in procedure:
                    self.assertTrue(
                        {
                            "step_number",
                            "action",
                            "responsible_person",
                            "instructions",
                            "expected_outcome",
                            "escalation_condition",
                            "sop_reference",
                        }.issubset(step)
                    )

                if index in {1, 2, 4}:
                    self.assertEqual(
                        assessment["primary_domain"],
                        "Academic Stress & Student Wellbeing",
                    )
                    self.assertEqual(
                        assessment["incident_type"],
                        "Academic Pressure & Emotional Support",
                    )
                    self.assertEqual(
                        assessment["recommended_first_responder"],
                        "Faculty Mentor / Student Support Coordinator (confirm locally)",
                    )
                    self.assertFalse(assessment["escalation_required"])
                    self.assertTrue(result["retrieval"]["retrieved_sections"])
                    self.assertTrue(
                        any(
                            item["source_doc_id"] == "MG-SYN-02"
                            for item in result["retrieval"]["retrieved_sections"]
                        )
                    )
                    self.assertTrue(
                        all(
                            item["is_approved_institutional_sop"] is False
                            for item in result["retrieval"]["retrieved_sections"]
                        )
                    )

                if index == 1:
                    self.assertEqual(
                        assessment["primary_setting"],
                        "College / Academic Institution",
                    )
                    self.assertEqual(assessment["affected_people"], ["Student"])
                    self.assertIn("Faculty Mentor", assessment["relevant_roles"])
                    self.assertEqual(
                        [step["action"] for step in result["response"]["operational_steps"]],
                        [
                            "Speak with the student privately and respectfully",
                            "Listen to the student's academic and emotional concerns",
                            "Clarify academic needs and check for any newly disclosed safety concern",
                            "Agree whether a department academic lead or HOD should be involved",
                            "Arrange locally available academic guidance with the student's agreement",
                            "Offer an optional referral to qualified counselling or wellbeing support",
                            "Assign a human support owner and agree a follow-up",
                            "Document the support and leave closure to an authorized human reviewer",
                        ],
                    )
                if immediate_escalation:
                        self.assertIn("Qualified emergency / wellbeing responder", triage["first_responder_role"])

    def test_description_only_classifies_and_routes_distinct_domains(self) -> None:
        scenarios = [
            (
                "academic",
                "A fictional student failed two exams, feels overwhelmed by academic pressure, and has started missing classes.",
                "Academic Stress & Student Wellbeing",
                "academic_distress",
                "academic",
            ),
            (
                "financial",
                "A fictional student's fee-payment portal showed a fraudulent payment request and an unauthorized transaction.",
                "Financial Integrity & Fee Payment Fraud",
                "financial_fraud_response",
                "payment",
            ),
            (
                "privacy",
                "A fictional student's private education record was shared publicly on social media without consent.",
                "Digital Privacy & Data Protection",
                "digital_privacy",
                "privacy",
            ),
            (
                "laboratory",
                "A fictional chemistry laboratory reports an unknown chemical spill near a workbench.",
                "Laboratory Chemical Safety",
                "laboratory_chemical_incident",
                "spill",
            ),
            (
                "food",
                "Several students report stomach discomfort after cafeteria lunch.",
                "Food Safety",
                "food_safety",
                "cafeteria",
                "Food Safety Officer",
            ),
            (
                "cyber_system_access",
                "The college IT team notices suspicious access to a college computer system. The access may be unauthorized, and the scope is not yet known.",
                "Digital Conduct & Cyber Safety",
                "cybersecurity",
                "it security",
                "IT Security",
            ),
            (
                "fire",
                "A fictional fire alarm reports smoke in the campus library corridor.",
                "Fire Safety & Evacuation",
                "fire_safety_incident",
                "evacuat",
            ),
            (
                "transport",
                "A fictional bus driver is using a mobile phone while driving students.",
                "Transportation Safety",
                "transportation_safety",
                "transport",
                "Transport Coordinator",
            ),
            (
                "cybersecurity",
                "Someone accessed a college email account without authorization.",
                "Digital Conduct & Cyber Safety",
                "cybersecurity",
                "account",
                "IT Security",
            ),
            (
                "scholarship",
                "A fictional student reports a delayed scholarship payment not credited to their account.",
                "Scholarship and Financial Aid",
                "scholarship_financial_aid",
                "scholarship",
                "Scholarship",
            ),
            (
                "electrical",
                "A fictional hostel resident reports exposed electrical wiring sparking in a corridor.",
                "Electrical and Infrastructure Safety",
                "electrical_infrastructure",
                "wiring",
                "Facilities",
            ),
            (
                "safeguarding",
                "A fictional student reports repeated harassment by classmates and requests confidential support.",
                "Safeguarding, Harassment & Anti-Bullying",
                "student_safeguarding",
                "harassment",
                "Safeguarding",
            ),
            (
                "medical",
                "A fictional person collapses unconscious during a college event.",
                "Medical Emergency",
                "medical_emergency",
                "medical",
                "Trained medical responder",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            scenario_scores = {}
            criteria_ids = set()
            for scenario in scenarios:
                name, description, expected_domain, expected_profile, procedure_term = scenario[:5]
                expected_responder = scenario[5] if len(scenario) > 5 else None
                result = execute_mindguard_workflow(
                    scenario_description=description,
                    notes="",
                    scenario_id=f"SCEN-AUTO-{name.upper()}",
                    kb_path=KB_PATH,
                    data_dir=Path(tmp) / name,
                    mock_mode=True,
                )
                results[name] = result
                self.assertEqual(result["intake"]["category"], expected_domain)
                self.assertEqual(
                    result["intake"]["assessment"]["domain_profile"],
                    expected_profile,
                )
                self.assertEqual(result["final"]["human_review_required"], "Yes")
                self.assertFalse(result["final"]["response_blocked"], f"{name} unexpectedly blocked")
                score_summary = result["final_json"]["score_summary"]
                self.assertIsInstance(score_summary["percentage"], (int, float))
                self.assertEqual(score_summary["evaluated_parameter_count"], 8)
                self.assertEqual(score_summary["available_marks"], 100)
                scenario_scores[name] = score_summary["percentage"]
                criteria_ids.add(
                    result["final_json"]["expected_evaluation_criteria"]["criteria_id"]
                )
                if name in {"fire", "transport", "laboratory", "electrical", "medical"}:
                    self.assertEqual(
                        result["intake"]["assessment"]["urgency"],
                        "immediate",
                        f"{name} should require immediate human action",
                    )
                elif name in {"financial", "cybersecurity", "cyber_system_access", "safeguarding", "food"}:
                    self.assertEqual(
                        result["intake"]["assessment"]["urgency"],
                        "prompt",
                        f"{name} should be routed for prompt human review",
                    )
                if expected_responder:
                    self.assertIn(expected_responder, result["triage"]["first_responder_role"])
                procedure = result["final"]["operational_procedure"]
                steps = procedure["3_step_by_step_procedure"]
                self.assertTrue(steps)
                self.assertIn(procedure_term, str(steps).lower())

                if name in {"financial", "privacy"}:
                    references = result["retrieval"]["retrieved_sections"]
                    self.assertFalse(any("tele-manas" in str(ref).lower() or "counsell" in str(ref).lower() for ref in references))
                    self.assertTrue(result["retrieval"]["missing_information"])
                if name in {"financial", "privacy", "laboratory", "fire"}:
                    references = result["retrieval"]["retrieved_sections"]
                    self.assertFalse(any("wellness" in str(ref).lower() or "tele-manas" in str(ref).lower() for ref in references))
                    self.assertFalse(result["final"]["completeness_passed"])

            self.assertEqual(len(criteria_ids), len(scenarios))
            self.assertGreater(len(set(scenario_scores.values())), 1)

            repeated_chemical = execute_mindguard_workflow(
                scenario_description=scenarios[3][1],
                notes="",
                scenario_id="SCEN-AUTO-LABORATORY-REPEAT",
                kb_path=KB_PATH,
                data_dir=Path(tmp) / "repeat",
                mock_mode=True,
            )
            self.assertEqual(
                repeated_chemical["final_json"]["parameter_evaluation"],
                results["laboratory"]["final_json"]["parameter_evaluation"],
            )

            poor_chemical = json.loads(json.dumps(results["laboratory"]))
            poor_response = poor_chemical["response"]
            poor_response["scenario_understanding"]["primary_domain"] = "Unrelated domain"
            poor_response["scenario_understanding"]["incident_type"] = "Unrelated incident"
            poor_response["immediate_action"]["first_responder"] = "Unrelated office"
            poor_response["escalation_and_communication"]["escalation_necessary"] = False
            for step in poor_response["operational_steps"]:
                step["action"] = "Continue routine work."
                step["instructions"] = "No action or notification is needed."
            poor_evaluation = evaluate_workflow_output(
                poor_chemical,
                expected_result=results["laboratory"]["final_json"]["expected_evaluation_criteria"],
            )
            self.assertLess(
                poor_evaluation["score_summary"]["percentage"],
                scenario_scores["laboratory"],
            )

            procedures = [
                str(result["final"]["operational_procedure"]["3_step_by_step_procedure"])
                for result in results.values()
            ]
            profiles = {
                result["intake"]["assessment"]["domain_profile"]
                for result in results.values()
            }
            self.assertEqual(len(set(procedures)), len(profiles))

    def test_institutional_payment_scam_uses_financial_workflow_and_requires_policy_review(self) -> None:
        description = (
            "A caller impersonates a college administration officer, threatens examination registration "
            "cancellation, sends a personal payment link, receives payment, and then becomes unreachable. "
            "The college needs to investigate and respond."
        )
        with tempfile.TemporaryDirectory() as tmp:
            result = execute_mindguard_workflow(
                scenario_description=description,
                category=None,
                notes="",
                scenario_id="SCEN-20261216-5E96-REGRESSION",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
            )

        self.assertEqual(
            result["intake"]["category"],
            "Financial Fraud / Payment Scam / Institutional Impersonation",
        )
        self.assertEqual(result["triage"]["scenario_profile"], "financial_fraud_response")
        self.assertTrue(result["triage"]["escalation_required"])
        self.assertTrue(result["triage"]["human_review_required"])
        self.assertIn("suspected", result["triage"]["reason"].lower())

        references = result["retrieval"]["retrieved_sections"]
        self.assertEqual([item["doc_id"] for item in references], ["MG-SYN-05"])
        self.assertFalse(references[0]["is_approved_institutional_sop"])
        self.assertTrue(any("not approved policy" in gap.lower() for gap in result["retrieval"]["missing_information"]))
        self.assertTrue(any("fee-payment fraud" in gap.lower() for gap in result["retrieval"]["missing_information"]))
        self.assertFalse(any("wellness" in str(ref).lower() or "academic stress" in str(ref).lower() for ref in references))

        final = result["final"]
        self.assertFalse(final["grounding_validated"])
        self.assertFalse(final["completeness_passed"])
        self.assertIn("Approved Relevant SOP Grounding", final["missing_sections"])
        self.assertTrue(final["scenario_match_validated"])
        procedure = final["operational_procedure"]
        procedure_text = str(procedure).lower()
        self.assertIn("finance", procedure_text)
        self.assertIn("payment", procedure_text)
        self.assertIn("qualified human review", procedure_text)
        self.assertIn("pause before making any further payment", references[0]["retrieved_text"].lower())
        self.assertIn("independently verified official channel", references[0]["retrieved_text"].lower())
        self.assertFalse(any("refund is guaranteed" in str(ref).lower() for ref in references))

    def test_ambiguous_payment_link_is_uncertain_and_requires_human_review(self) -> None:
        intake = run_intake_agent(
            scenario_description=(
                "A fictional student receives a payment link related to examination registration, but "
                "the sender and payment instructions have not been independently verified."
            ),
            category=None,
        )
        triage = run_safety_triage_agent(intake)
        self.assertTrue(intake["classification_uncertain"])
        self.assertEqual(intake["context"]["auto_classification"]["scenario_profile"], "financial_fraud_response")
        self.assertTrue(triage["classification_uncertain"])
        self.assertTrue(triage["human_review_required"])

    def test_reported_privacy_scenario_and_final_review_relevance_guard(self) -> None:
        description = (
            "A student reports that another student shared private photographs and private messages on "
            "social media without consent. Classmates are forwarding the content and making insulting comments."
        )
        expected_domain = "Digital Privacy Violation / Online Harassment"

        with tempfile.TemporaryDirectory() as tmp:
            result = execute_mindguard_workflow(
                scenario_description=description,
                category=None,
                notes="",
                scenario_id="SCEN-20261216-A435",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
            )

            self.assertEqual(result["intake"]["category"], expected_domain)
            self.assertEqual(result["intake"]["auto_domain"], expected_domain)
            self.assertIn(
                "Online Harassment / Cyberbullying",
                result["intake"]["context"]["auto_classification"]["secondary_concerns"],
            )
            self.assertEqual(result["triage"]["scenario_profile"], "cyber_digital_safety")
            self.assertEqual(result["triage"]["scenario_domain"], expected_domain)
            self.assertIn("Online Harassment", result["triage"]["concern_nature"])
            self.assertEqual(
                result["response"]["scenario_understanding"]["auto_domain"],
                expected_domain,
            )
            self.assertIn(
                "Online Harassment / Cyberbullying",
                result["response"]["scenario_understanding"]["secondary_concerns"],
            )
            references = result["retrieval"]["retrieved_sections"]
            self.assertEqual([item["doc_id"] for item in references], ["MG-SYN-04"])
            self.assertFalse(references[0]["is_approved_institutional_sop"])
            response_documents = result["response"]["sop_references"]["documents"]
            self.assertEqual([item["doc_id"] for item in response_documents], ["MG-SYN-04"])
            self.assertFalse(response_documents[0]["is_approved_institutional_sop"])
            self.assertEqual(
                result["final"]["operational_procedure"]["1_scenario_understanding"]["auto_domain"],
                expected_domain,
            )
            self.assertTrue(result["final"]["scenario_match_validated"])
            self.assertFalse(result["final"]["grounding_validated"])
            self.assertFalse(result["final"]["completeness_passed"])
            self.assertFalse(result["final"]["response_blocked"])
            self.assertIn("privacy", result["response"]["operational_summary"].lower())

            procedure_text = str(result["final"]["operational_procedure"]).lower()
            self.assertIn("private photographs", procedure_text)
            self.assertIn("platform", procedure_text)
            self.assertIn("do not forward, repost, download", procedure_text)
            self.assertIn("avoid contacting alleged distributors", procedure_text)
            self.assertNotIn("tele-manas", procedure_text)
            self.assertNotIn("academic stress", procedure_text)
            self.assertNotIn("hostel warden", procedure_text)

            audit_events = load_audit_logs(Path(tmp))
            self.assertTrue(audit_events)
            self.assertTrue(
                all(event["scenario_category"] == expected_domain for event in audit_events)
            )

        with tempfile.TemporaryDirectory() as tmp:
            unclear_digital = execute_mindguard_workflow(
                scenario_description=(
                    "A fictional student receives an unclear message online about a campus matter and seeks guidance."
                ),
                category=None,
                notes="",
                scenario_id="SCEN-UNCLEAR-DIGITAL-01",
                kb_path=KB_PATH,
                data_dir=Path(tmp),
                mock_mode=True,
            )
            self.assertEqual(unclear_digital["triage"]["scenario_profile"], "general_support")
            uncertain_procedure = str(unclear_digital["final"]["operational_procedure"]).lower()
            self.assertNotIn("contact the alleged offender", uncertain_procedure)
            self.assertNotIn("confront the alleged offender", uncertain_procedure)
            self.assertFalse(unclear_digital["final"]["response_blocked"])

        intake = run_intake_agent(scenario_description=description, category=None)
        triage = run_safety_triage_agent(intake)
        blocked = run_final_review_agent(
            intake_data=intake,
            triage_data=triage,
            retrieval_data={
                "retrieved_sections": [
                    {
                        "doc_id": "SOP-FICTIONAL-02",
                        "title": "Fictional Academic Stress and Wellness Support",
                        "section_reference": "Sample",
                        "retrieved_text": "Academic stress, counselling, Tele-MANAS, and WHO PFA support.",
                        "verification_status": "Fictional Demonstration Sample",
                    }
                ],
                "kb_doc_ids": ["SOP-FICTIONAL-02"],
                "missing_information": ["No digital privacy SOP is present."],
                "kb_gap_notice": "No matching SOP passages were retrieved.",
            },
            response_data={
                "scenario_understanding": {
                    "auto_domain": expected_domain,
                    "scenario_summary": description,
                },
                "operational_summary": "General wellness support and counselling are recommended.",
                "immediate_action": {
                    "first_responder": "First-Line Campus Staff",
                    "what_to_do": "Contact the alleged sender to discuss the images.",
                    "what_to_avoid": "None specified.",
                    "immediate_support_required": "Counselling.",
                },
                "operational_steps": [
                    {
                        "step_number": 1,
                        "responsible_person": "First-Line Campus Staff",
                        "action": "Provide counselling",
                        "instructions": "Contact the alleged sender about the private messages.",
                        "notify_whom": "Campus counsellor",
                        "expected_outcome": "Wellness support is provided.",
                        "escalation_condition": "Refer to a warden if needed.",
                    }
                ],
                "escalation_and_communication": {
                    "escalation_necessary": "No",
                    "whom_to_inform": ["Campus counsellor"],
                },
                "follow_up_procedure": ["Schedule a counselling follow-up."],
                "human_review_guidance": "Qualified human review is required.",
                "generated_suggestions": [],
            },
        )
        self.assertTrue(blocked["response_blocked"])
        self.assertFalse(blocked["completeness_passed"])
        self.assertFalse(blocked["grounding_validated"])
        self.assertEqual(blocked["retrieved_sections"], [])
        self.assertIn("Scenario-to-Procedure Relevance", blocked["missing_sections"])
        self.assertIn("Safe Reporting and Contact", blocked["missing_sections"])
        self.assertEqual(blocked["status"], "Blocked")


if __name__ == "__main__":
    unittest.main()
