"""UI integration tests for all 6 Streamlit pages, consecutive case auto-selection, and Audit filters."""

from __future__ import annotations

import copy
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

from services.audit_service import load_scenarios, save_scenario_record  # noqa: E402


class TestMindGuardStreamlitUI(unittest.TestCase):
    def test_load_legacy_saved_case_without_final_json(self) -> None:
        scenario_id = "SCEN-LEGACY-LOAD-01"
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            save_scenario_record(
                data_dir,
                {
                    "scenario_id": scenario_id,
                    "case_status": "Pending",
                    "category": "Academic Stress & Student Wellbeing",
                    "human_review_required": "Yes",
                    "workflow_completed": True,
                },
            )
            with patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "",
                    "MINDGUARD_DATA_DIR": str(data_dir),
                },
                clear=False,
            ):
                at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
                at.run()
                self.assertFalse(at.exception)
                at.sidebar.radio[0].set_value("Scenario Assessment").run()
                at.selectbox(key="assessment_saved_result_id").set_value(scenario_id).run()
                at.button(key="load_saved_assessment").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(
                    at.session_state["last_result"]["scenario_id"],
                    scenario_id,
                )
                self.assertEqual(
                    at.session_state["last_result"]["case_status"],
                    "Pending",
                )
                self.assertIn(
                    "final JSON and score report cannot be reconstructed",
                    "\n".join(item.value for item in at.warning),
                )

    def test_exact_chemical_spill_report_renders_in_streamlit(self) -> None:
        description = (
            "During a chemistry practical session, a laboratory assistant notices an unknown "
            "chemical liquid spilled near a workbench. Several students are present, and the "
            "chemical container label is damaged. Nobody has reported exposure or injuries."
        )
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "",
                    "MINDGUARD_DATA_DIR": tmp,
                },
                clear=False,
            ):
                at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
                at.run()
                at.sidebar.radio[0].set_value("Scenario Assessment").run()
                at.text_area[0].set_value(description)
                at.button(key="FormSubmitter:scenario_form-Run Assessment").click().run()

        self.assertFalse(at.exception)
        report = at.session_state["last_result"]["final_json"]
        self.assertEqual(report["scenario"]["domain"], "Laboratory Safety")
        self.assertEqual(report["score_summary"]["evaluation_status"], "COMPLETE")
        self.assertIsInstance(report["score_summary"]["percentage"], (int, float))
        rendered = "\n".join(item.value for item in at.markdown)
        self.assertIn("🏆 FINAL EVALUATION SCORE:", rendered)
        self.assertIn(
            f"{report['score_summary']['percentage']:g} / 100",
            rendered,
        )
        self.assertNotIn("Independently Expected Actions", rendered)
        self.assertNotIn("Expected vs. Generated Action Comparison", rendered)
        self.assertNotIn("Evaluated Parameters", rendered)
        self.assertNotIn("Overall Percentage", rendered)
        self.assertNotIn("PROVISIONAL", rendered)
        self.assertNotIn("parameter_evaluation", rendered)
        self.assertEqual(rendered.count("FINAL EVALUATION SCORE"), 1)
        self.assertLess(
            rendered.index("FINAL EVALUATION SCORE"),
            rendered.index("1. Scenario Summary"),
        )
        metrics = "\n".join(f"{item.label}: {item.value}" for item in at.metric)
        self.assertNotIn("Final Evaluation Score", metrics)

    def test_all_pages_consecutive_case_selection_and_audit_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "",
                    "MINDGUARD_DATA_DIR": str(tmp_path),
                },
                clear=False,
            ):
                at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=25)
                at.run()
                self.assertFalse(at.exception)

                # Navigate through all 7 sidebar pages without error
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

                # Consecutive Scenario 1 submission
                at.sidebar.radio[0].set_value("Scenario Assessment").run()
                self.assertFalse(any(box.label == "Scenario Category" for box in at.selectbox))
                self.assertEqual(len(at.button), 1)
                at.text_area[0].set_value(
                    "A second-year engineering student failed two internal examinations. "
                    "The student is worried about semester exams, has difficulty concentrating "
                    "and is afraid of disappointing their family. They approach their faculty mentor for help."
                )
                at.button(key="FormSubmitter:scenario_form-Run Assessment").click().run()
                self.assertFalse(at.exception)

                first_sid = at.session_state["assess_select_case"]
                self.assertTrue(first_sid.startswith("SCEN-"))
                first_result = at.session_state["last_result"]
                self.assertEqual(
                    first_result["intake"]["category"],
                    "Academic Stress & Student Wellbeing",
                )
                self.assertEqual(
                    first_result["final"]["category"],
                    first_result["intake"]["category"],
                )
                self.assertEqual(
                    first_result["intake"]["assessment"]["incident_type"],
                    "Academic Pressure & Emotional Support",
                )
                self.assertEqual(
                    first_result["intake"]["assessment"]["primary_setting"],
                    "College / Academic Institution",
                )
                self.assertEqual(
                    first_result["intake"]["assessment"]["affected_people"],
                    ["Student"],
                )
                self.assertIn(
                    "Faculty Mentor",
                    first_result["intake"]["assessment"]["relevant_roles"],
                )
                self.assertEqual(
                    first_result["triage"]["first_responder_role"],
                    "Faculty Mentor / Student Support Coordinator (confirm locally)",
                )
                self.assertTrue(first_result["human_review_required"])
                self.assertTrue(first_result["retrieval"]["retrieved_sections"])
                all_md = "\n".join(m.value for m in at.markdown)
                self.assertIn("1. Scenario Summary", all_md)
                self.assertIn("4. Detailed Operational Procedure", all_md)
                self.assertIn("10. Safety Disclaimer", all_md)
                self.assertIn("FINAL EVALUATION SCORE", all_md)
                self.assertIn("OPERATIONAL PROCEDURE OVERALL EVALUATION", all_md)
                self.assertIn("Academic Stress & Student Wellbeing", all_md)
                self.assertNotIn("Parameter-Based Score Report", all_md)
                self.assertNotIn("Expected vs. Generated Action Comparison", all_md)
                self.assertNotIn("Evaluated Parameters", all_md)
                self.assertNotIn("Overall Percentage", all_md)
                self.assertNotIn("parameter_evaluation", all_md)
                self.assertEqual(all_md.count("FINAL EVALUATION SCORE"), 1)
                self.assertEqual(len(first_result["final_json"]["parameter_evaluation"]), 8)
                self.assertEqual(first_result["final_json"]["score_summary"]["maximum_marks"], 100)
                score_rows = {
                    item["parameter"]: item
                    for item in first_result["final_json"]["parameter_evaluation"]
                }
                self.assertEqual(
                    {
                        name: item["maximum_marks"]
                        for name, item in score_rows.items()
                    },
                    {
                        "Domain Classification": 15,
                        "Incident Classification": 10,
                        "SOP Relevance": 15,
                        "Safety Assessment": 15,
                        "Escalation Decision": 15,
                        "First Responder Selection": 10,
                        "Grounding Validation": 10,
                        "Response Completeness": 10,
                    },
                )
                self.assertEqual(score_rows["SOP Relevance"]["status"], "BAD")
                self.assertEqual(score_rows["SOP Relevance"]["obtained_marks"], 0)
                self.assertEqual(score_rows["Grounding Validation"]["status"], "BAD")
                self.assertEqual(score_rows["Grounding Validation"]["obtained_marks"], 0)
                self.assertTrue(
                    all(
                        item["status"]
                        in {"GOOD", "BAD", "NEEDS IMPROVEMENT", "NOT EVALUATED", "NOT VALIDATED"}
                        for item in score_rows.values()
                    )
                )
                score_summary = first_result["final_json"]["score_summary"]
                evaluated_rows = [
                    item
                    for item in score_rows.values()
                    if item["status"] not in {"NOT EVALUATED", "NOT VALIDATED"}
                ]
                self.assertEqual(
                    score_summary["available_marks"],
                    sum(item["maximum_marks"] for item in evaluated_rows),
                )
                self.assertEqual(
                    score_summary["obtained_marks"],
                    sum(item["obtained_marks"] or 0 for item in evaluated_rows),
                )
                self.assertEqual(
                    score_summary["percentage"],
                    score_summary["obtained_marks"],
                )
                self.assertIn("failed_parameters", score_summary)
                self.assertIn("missing_evidence", score_summary)
                self.assertIn("improvement_recommendations", score_summary)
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
                self.assertIn("FINAL EVALUATION SCORE", all_md)
                self.assertIn(f"{score_summary['percentage']:g} / 100", all_md)

                at.session_state["last_result"] = None
                at.run()
                at.selectbox(key="assessment_saved_result_id").set_value(first_sid).run()
                at.button(key="load_saved_assessment").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(
                    at.session_state["last_result"]["final_json"]["scenario_id"],
                    first_sid,
                )
                saved_rendered = "\n".join(item.value for item in at.markdown)
                self.assertIn("FINAL EVALUATION SCORE", saved_rendered)
                self.assertNotIn("Evaluated Parameters", saved_rendered)

                missing_response_result = copy.deepcopy(first_result)
                missing_response_result.pop("response", None)
                missing_response_result.pop("agent_results", None)
                at.session_state["last_result"] = missing_response_result
                at.run()
                self.assertFalse(at.exception)
                pending_rendered = "\n".join(item.value for item in at.markdown)
                self.assertIn("Evaluation pending", pending_rendered)
                self.assertNotIn(
                    f'{score_summary["percentage"]:g} / 100',
                    pending_rendered,
                )

                at.session_state["last_result"] = first_result
                at.run()
                self.assertFalse(at.exception)

                partial_result = copy.deepcopy(first_result)
                partial_json = partial_result["final_json"]
                for item in partial_json["parameter_evaluation"]:
                    if item["parameter"] == "Response Completeness":
                        item["obtained_marks"] = 10
                        item["status"] = "GOOD"
                    else:
                        item["obtained_marks"] = None
                        item["status"] = "NOT EVALUATED"
                partial_json["score_summary"].update(
                    {
                        "obtained_marks": 10,
                        "available_marks": 10,
                        "total_marks": 100,
                        "maximum_marks": 100,
                        "percentage": 10,
                        "percentage_basis": (
                            "Provisional only: 1/8 parameters evaluated; 10/10 evaluated marks "
                            "(10/100 maximum marks evaluated). No overall percentage or final score is assigned."
                        ),
                        "final_result": "GOOD",
                        "overall_status": "GOOD",
                        "evaluation_status": "PROVISIONAL",
                        "critical_failures": [],
                    }
                )
                at.session_state["last_result"] = partial_result
                at.run()
                self.assertFalse(at.exception)
                refreshed_summary = at.session_state["last_result"]["final_json"]["score_summary"]
                self.assertEqual(
                    refreshed_summary["percentage"],
                    refreshed_summary["obtained_marks"],
                )
                partial_rendered = "\n".join(item.value for item in at.markdown)
                self.assertIn("FINAL EVALUATION SCORE", partial_rendered)
                self.assertIn(f"{refreshed_summary['percentage']:g} / 100", partial_rendered)
                self.assertNotIn("PROVISIONAL", partial_rendered)
                self.assertNotIn("Response Completeness", partial_rendered)

                stale_result = copy.deepcopy(first_result)
                stale_result.pop("final_json")
                stale_result["final"].pop("final_json", None)
                at.session_state["last_result"] = stale_result
                at.run()
                self.assertFalse(at.exception)
                warning_text = "\n".join(item.value for item in at.warning)
                self.assertNotIn("structured JSON response is not available", warning_text)
                self.assertIsInstance(
                    at.session_state["last_result"].get("final_json"),
                    dict,
                )

                # Consecutive Scenario 2 submission: Resolution dropdown MUST auto-switch to Scenario 2!
                at.text_area[0].set_value(
                    "A fictional hostel resident expressed suicidal intent and thoughts of self-harm."
                )
                at.button(key="FormSubmitter:scenario_form-Run Assessment").click().run()
                self.assertFalse(at.exception)

                second_sid = at.session_state["assess_select_case"]
                self.assertNotEqual(first_sid, second_sid)
                self.assertEqual(at.session_state["dash_select_case"], second_sid)

                # Case Resolution caption and submit button must explicitly target Scenario 2
                all_captions = "\n".join(c.value for c in at.caption)
                self.assertIn(f"Active Case: **{second_sid}**", all_captions)
                self.assertIn("Escalation Required: **Yes**", all_captions)
                self.assertIn("Escalation Initiated: **No**", all_captions)
                self.assertIn("Human Handoff Completed: **No**", all_captions)

                # Update ONLY Scenario 2 via its isolated form widgets & verify Scenario 1 stays untouched
                at.text_input(key=f"assess_person_{second_sid}").set_value("Dr. Meera Nair")
                at.selectbox(key=f"assess_escalation_initiated_{second_sid}").set_value("Yes")
                at.selectbox(key=f"assess_handoff_completed_{second_sid}").set_value("Yes")
                at.selectbox(key=f"assess_handoff_acknowledged_{second_sid}").set_value("Yes")
                at.selectbox(key=f"assess_rev_{second_sid}").set_value("Yes")
                at.selectbox(key=f"assess_status_{second_sid}").set_value("Resolved")
                at.selectbox(key=f"assess_f24_{second_sid}").set_value("Completed")
                at.selectbox(key=f"assess_f7_{second_sid}").set_value("Completed")
                at.text_input(key=f"assess_handoff_recipient_{second_sid}").set_value("Crisis Response Lead")
                at.text_input(key=f"assess_handoff_timestamp_{second_sid}").set_value(
                    "2026-12-16T15:00:00+05:30"
                )
                at.text_input(key=f"assess_handoff_channel_{second_sid}").set_value(
                    "Verified institutional case system"
                )
                at.text_area(key=f"assess_details_{second_sid}").set_value(
                    "Immediate crisis lead intervention and Tele-MANAS clinical handoff completed."
                )
                at.text_input(key=f"assess_reviewer_{second_sid}").set_value("Reviewer B")
                at.text_input(key=f"assess_authority_{second_sid}").set_value("Qualified campus reviewer")
                at.text_area(key=f"assess_review_notes_{second_sid}").set_value(
                    "Reviewed the handoff and confirmed all required review details."
                )
                at.text_area(key=f"assess_resolution_notes_{second_sid}").set_value(
                    "Documented the case outcome and both completed follow-up checks."
                )
                at.button(key=f"FormSubmitter:assess_resolution_form_{second_sid}-Validate & Update Case ({second_sid})").click().run()
                self.assertFalse(at.exception)

                stored = {s["scenario_id"]: s for s in load_scenarios(tmp_path)}
                self.assertEqual(stored[second_sid]["case_status"], "Resolved")
                self.assertEqual(stored[second_sid]["assigned_support_person"], "Dr. Meera Nair")
                self.assertEqual(stored[second_sid]["escalation_initiated"], "Yes")
                self.assertEqual(stored[second_sid]["human_handoff_completed"], "Yes")
                self.assertEqual(stored[second_sid]["followup_24h_status"], "Completed")
                self.assertEqual(stored[first_sid]["case_status"], "Pending")
                self.assertEqual(stored[first_sid]["assigned_support_person"], "")

                # Dashboard resolution panel must also show Scenario 2 selected & updated details
                at.sidebar.radio[0].set_value("Dashboard").run()
                self.assertFalse(at.exception)
                dash_captions = "\n".join(c.value for c in at.caption)
                self.assertIn(f"Active Case: **{second_sid}**", dash_captions)
                self.assertIn("Current Backend Status: **Resolved**", dash_captions)

                # Audit Logs page & filters render cleanly
                at.sidebar.radio[0].set_value("Audit Logs").run()
                self.assertFalse(at.exception)
                at.selectbox(key="audit_lifecycle_filter").set_value("Completed Cases (Resolved)").run()
                self.assertFalse(at.exception)

                # Integrated scoring is attached to the ordinary scenario workflow output.
                self.assertEqual(
                    len(at.session_state["last_result"]["final_json"]["parameter_evaluation"]),
                    8,
                )


if __name__ == "__main__":
    unittest.main()
