"""End-to-end 5-agent workflow orchestrator with full JSON event audit logging."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents import (
    run_final_review_agent,
    run_intake_agent,
    run_response_agent,
    run_safety_triage_agent,
    run_sop_retrieval_agent,
)
from agents.intake_agent import generate_scenario_id
from services.audit_service import (
    ensure_scenario_id_available,
    log_audit_event,
    persist_refreshed_evaluation,
    save_scenario_record,
)
from services.llm_service import LLMServiceError
from services.parameter_evaluation import (
    PARAMETER_MARKS,
    build_final_json,
    evaluate_workflow_output,
    resolve_expected_result,
)


def _attach_final_json(
    workflow_output: dict[str, Any],
    final_json: dict[str, Any],
) -> None:
    """Keep the top-level, final-review, and agent-result views in sync."""
    final_output = workflow_output.get("final")
    if not isinstance(final_output, dict):
        final_output = {}
        workflow_output["final"] = final_output
    scenario = final_json.get("scenario") or {}
    safety = final_json.get("safety_assessment") or {}
    retrieval = final_json.get("sop_retrieval") or {}
    responsibility = final_json.get("responsibility") or {}
    review = final_json.get("final_review") or {}
    answer = final_json.get("final_answer") or {}
    final_output.setdefault("scenario_id", final_json.get("scenario_id"))
    final_output.setdefault("category", scenario.get("domain", "Not determined"))
    final_output.setdefault(
        "operational_summary",
        answer.get("operational_conclusion", "Operational summary is unavailable in this saved result."),
    )
    final_output.setdefault("case_status", final_json.get("case_status", "Not available"))
    final_output.setdefault(
        "human_review_required",
        "Yes" if final_json.get("human_review_required", True) else "No",
    )
    final_output.setdefault(
        "imminent_danger",
        bool(safety.get("immediate_escalation_required")),
    )
    final_output.setdefault(
        "requires_escalation",
        bool(responsibility.get("escalation_required")),
    )
    final_output.setdefault(
        "grounding_validated",
        review.get("grounding_status") == "VALIDATED",
    )
    final_output.setdefault(
        "sop_grounding_status",
        review.get("grounding_status", retrieval.get("grounding_status", "NOT_VALIDATED")),
    )
    final_output.setdefault("warnings", list(review.get("warnings") or []))
    final_output.setdefault(
        "missing_information",
        list(retrieval.get("missing_information") or []),
    )
    if "retrieved_sections" not in final_output:
        evidence = retrieval.get("evidence") or []
        documents = {
            str(item.get("doc_id", "")): item
            for item in retrieval.get("retrieved_documents") or []
            if isinstance(item, dict)
        }
        final_output["retrieved_sections"] = [
            {
                "doc_id": item.get("doc_id", "UNKNOWN"),
                "title": documents.get(str(item.get("doc_id", "")), {}).get(
                    "title", "Untitled SOP"
                ),
                "score": "Unavailable in saved final JSON",
                "issuing_organization": "Unavailable in saved final JSON",
                "publication_date": "Unavailable in saved final JSON",
                "section_reference": item.get("section_reference", "Unavailable"),
                "verification_status": "Unavailable in saved final JSON",
                "url": "Unavailable in saved final JSON",
                "retrieved_text": item.get("text", ""),
            }
            for item in evidence
            if isinstance(item, dict)
        ]
    final_output["final_json"] = final_json
    final_output["parameter_evaluation"] = final_json.get("parameter_evaluation", [])
    final_output["score_summary"] = final_json.get("score_summary", {})

    workflow_output["final_json"] = final_json
    workflow_output["scenario_id"] = final_json.get(
        "scenario_id", workflow_output.get("scenario_id")
    )
    workflow_output["scenario"] = final_json.get("scenario", {})
    workflow_output["safety_assessment"] = final_json.get("safety_assessment", {})
    workflow_output["sop_retrieval"] = final_json.get("sop_retrieval", {})
    workflow_output["operational_procedure"] = final_json.get(
        "operational_procedure", []
    )
    workflow_output["parameter_evaluation"] = final_json.get(
        "parameter_evaluation", []
    )
    workflow_output["score_summary"] = final_json.get("score_summary", {})
    workflow_output["expected_evaluation_criteria"] = final_json.get(
        "expected_evaluation_criteria", {}
    )
    workflow_output["action_comparison"] = final_json.get("action_comparison", [])
    workflow_output["correct_actions"] = final_json.get("correct_actions", [])
    workflow_output["partially_correct_actions"] = final_json.get(
        "partially_correct_actions", []
    )
    workflow_output["missing_actions"] = final_json.get("missing_actions", [])
    workflow_output["incorrect_actions"] = final_json.get("incorrect_actions", [])
    workflow_output["unsafe_actions"] = final_json.get("unsafe_actions", [])
    workflow_output["evaluation_rubric_version"] = final_json.get(
        "evaluation_rubric_version", "scenario-eval-v3"
    )
    workflow_output["final_answer"] = final_json.get("final_answer", {})
    workflow_output["case_status"] = final_json.get(
        "case_status", final_output.get("case_status", "Not available")
    )
    workflow_output["human_review_required"] = bool(
        final_json.get("human_review_required", True)
    )

    if not isinstance(workflow_output.get("steps"), list):
        workflow_output["steps"] = []

    if not isinstance(workflow_output.get("response"), dict):
        procedure = final_json.get("operational_procedure") or []
        workflow_output["response"] = {
            "scenario_understanding": {
                "scenario_id": final_json.get("scenario_id"),
                "scenario_category": scenario.get("domain", "Not determined"),
                "auto_domain": scenario.get("domain", "Not determined"),
                "primary_domain": scenario.get("domain", "Not determined"),
                "incident_type": scenario.get("incident_type", "Not determined"),
                "primary_setting": scenario.get("setting", "Not stated"),
                "affected_people": scenario.get("affected_people") or [],
                "scenario_summary": scenario.get("description", ""),
                "mentioned_roles": [],
                "classification_uncertain": None,
            },
            "immediate_action": {
                "first_responder": responsibility.get(
                    "first_responder", "Not recorded in saved final JSON"
                ),
                "what_to_do": answer.get(
                    "operational_conclusion", "Not recorded in saved final JSON"
                ),
                "what_to_avoid": "Not recorded in saved final JSON",
                "immediate_support_required": (
                    "Qualified human review is required."
                    if final_json.get("human_review_required", True)
                    else "Not recorded in saved final JSON"
                ),
            },
            "operational_steps": [
                {
                    "step_number": item.get("step_number", item.get("step")),
                    "title": item.get("title", "Operational step"),
                    "action": item.get("action", "Not recorded"),
                    "instructions": item.get("instructions", "Not recorded"),
                    "responsible_person": item.get(
                        "responsible_person", "Not recorded"
                    ),
                    "notify_whom": "Not recorded in saved final JSON",
                    "expected_outcome": item.get("expected_outcome", "Not recorded"),
                    "escalation_condition": item.get(
                        "escalation_condition", "Not recorded"
                    ),
                    "reason": item.get("reason", "Not recorded"),
                    "sop_reference": item.get(
                        "sop_reference", "No relevant SOP evidence retrieved."
                    ),
                    "status": item.get("status", "PENDING"),
                }
                for item in procedure
                if isinstance(item, dict)
            ],
            "escalation_and_communication": {
                "escalation_necessary": (
                    "Required" if responsibility.get("escalation_required") else "Not indicated"
                ),
                "whom_to_inform": (
                    [responsibility["first_responder"]]
                    if responsibility.get("first_responder")
                    else []
                ),
                "why_notification_required": "See saved final JSON responsibility and safety assessment.",
                "emergency_action": "Use verified local procedures if immediate danger is present.",
            },
            "follow_up_procedure": [],
        }

    if all(
        isinstance(workflow_output.get(key), dict)
        for key in ("intake", "triage", "retrieval", "response")
    ):
        workflow_output["agent_results"] = {
            "intake": workflow_output["intake"],
            "safety_triage": workflow_output["triage"],
            "sop_retrieval": workflow_output["retrieval"],
            "response": workflow_output["response"],
            "final_review": final_output,
        }


def _is_current_evaluation(final_json: dict[str, Any]) -> bool:
    """Reject legacy score summaries that are incomplete or internally inconsistent."""
    if final_json.get("evaluation_rubric_version") != "scenario-eval-v3":
        return False
    if not isinstance(final_json.get("expected_evaluation_criteria"), dict):
        return False
    if not isinstance(final_json.get("action_comparison"), list):
        return False

    scores = final_json.get("parameter_evaluation")
    summary = final_json.get("score_summary")
    if not isinstance(scores, list) or not isinstance(summary, dict) or len(scores) != len(PARAMETER_MARKS):
        return False

    by_name = {item.get("parameter"): item for item in scores if isinstance(item, dict)}
    if set(by_name) != set(PARAMETER_MARKS) or len(by_name) != len(scores):
        return False

    evaluated = []
    for name, maximum in PARAMETER_MARKS.items():
        item = by_name[name]
        if item.get("maximum_marks") != maximum:
            return False
        status = item.get("status")
        obtained = item.get("obtained_marks")
        if status in {"NOT EVALUATED", "NOT VALIDATED"}:
            if obtained is not None:
                return False
        elif isinstance(obtained, (int, float)) and not isinstance(obtained, bool):
            if not 0 <= obtained <= maximum:
                return False
            evaluated.append(item)
        else:
            return False

    obtained_total = round(sum(float(item["obtained_marks"]) for item in evaluated), 2)
    available_total = sum(int(item["maximum_marks"]) for item in evaluated)
    evaluated_count = len(evaluated)
    if summary.get("parameter_count") != len(PARAMETER_MARKS):
        return False
    if summary.get("evaluated_parameter_count") != evaluated_count:
        return False
    if summary.get("obtained_marks") != obtained_total:
        return False
    if summary.get("available_marks") != available_total:
        return False
    if summary.get("evaluation_status") != ("COMPLETE" if evaluated_count == len(PARAMETER_MARKS) else "PROVISIONAL"):
        return False
    if evaluated_count == len(PARAMETER_MARKS):
        percentage = round(obtained_total, 2)
        return summary.get("percentage") == percentage and available_total == 100
    return summary.get("percentage") is None


def ensure_final_json(
    workflow_output: dict[str, Any],
    data_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Return or reconstruct a saved JSON result from the five available agent outputs."""
    final_output = workflow_output.get("final")
    nested_json = (
        final_output.get("final_json") if isinstance(final_output, dict) else None
    )
    existing_json = workflow_output.get("final_json")
    if not isinstance(existing_json, dict):
        existing_json = nested_json
    if isinstance(existing_json, dict) and _is_current_evaluation(existing_json):
        _attach_final_json(workflow_output, existing_json)
        return existing_json

    agent_results = workflow_output.get("agent_results")
    if isinstance(agent_results, dict):
        for key, agent_key in (
            ("intake", "intake"),
            ("triage", "safety_triage"),
            ("retrieval", "sop_retrieval"),
            ("response", "response"),
            ("final", "final_review"),
        ):
            if not isinstance(workflow_output.get(key), dict):
                result = agent_results.get(agent_key)
                if isinstance(result, dict):
                    workflow_output[key] = result

    if not all(
        isinstance(workflow_output.get(key), dict)
        for key in ("intake", "triage", "retrieval", "response", "final")
    ):
        if isinstance(existing_json, dict):
            workflow_output["evaluation_refresh_unavailable"] = (
                "The saved score report is from an older rubric, and the persisted five-agent "
                "outputs needed to recalculate it are unavailable."
            )
        return None

    evaluation = evaluate_workflow_output(workflow_output)
    final_json = build_final_json(workflow_output, evaluation)
    _attach_final_json(workflow_output, final_json)
    if isinstance(existing_json, dict) and data_dir is not None:
        workflow_output["evaluation_refreshed"] = persist_refreshed_evaluation(
            data_dir,
            workflow_output,
            final_json,
        )
    return final_json


def execute_mindguard_workflow(
    *,
    scenario_description: str,
    category: str | None = None,
    notes: str,
    scenario_id: str | None,
    kb_path: Path,
    data_dir: Path,
    extra_docs: list[dict[str, Any]] | None = None,
    mock_mode: bool = True,
    model_name: str | None = None,
    expected_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run all 5 agents sequentially, persisting structured JSON audit logs and scenario summaries."""
    mode_str = "Mock" if mock_mode else "LLM"
    provisional_id = (scenario_id or "").strip() or generate_scenario_id()
    clean_category = (category or "Auto").strip()

    # 1. Intake Agent (log sanitized RESPONSE_BLOCKED event if validation/PII guard fails)
    try:
        intake = run_intake_agent(
            scenario_description=scenario_description,
            category=clean_category,
            notes=notes,
            scenario_id=provisional_id,
        )
    except ValueError as exc:
        # Store only sanitized reason (never raw PII string)
        sanitized_reason = (
            "Input blocked by PII guard (synthetic data only)"
            if "personal" in str(exc).lower() or "pii" in str(exc).lower() or "synthetic" in str(exc).lower()
            else str(exc)
        )
        log_audit_event(
            data_dir,
            provisional_id,
            "Intake Agent",
            "Blocked invalid or non-synthetic scenario input",
            "Blocked",
            mode_str,
            scenario_category=clean_category,
            workflow_status="Blocked",
            event_name="RESPONSE_BLOCKED",
            escalation_flag=False,
            human_review_flag=False,
            error_or_blocked_details=sanitized_reason,
        )
        raise

    sid = intake["scenario_id"]
    expected_criteria = resolve_expected_result(
        intake["normalized_description"],
        expected_result,
        sid,
        intake["assessment"],
    )
    ensure_scenario_id_available(data_dir, sid)
    log_audit_event(
        data_dir,
        sid,
        "System / Workflow",
        f"Scenario Created (category={intake['category']})",
        "Created",
        mode_str,
        scenario_category=intake["category"],
        workflow_status="In Progress",
        event_name="SCENARIO_CREATED",
        scenario_assessment=intake["assessment"],
    )
    log_audit_event(
        data_dir,
        sid,
        "Intake Agent",
        "Validated and normalized synthetic scenario",
        "Success",
        mode_str,
        scenario_category=intake["category"],
        workflow_status="In Progress",
        event_name="INPUT_VALIDATED",
    )

    # 2. Safety Triage Agent
    triage = run_safety_triage_agent(intake)
    esc_flag = bool(triage.get("escalation_required") or triage.get("imminent_danger"))
    hr_flag = bool(triage.get("human_review_required", True))
    derived_concern = str(triage.get("description_derived_concern") or triage.get("concern_nature", ""))
    triage_decision = str(triage.get("triage_decision") or triage.get("routing_status", ""))
    esc_reason = str(triage.get("reason", "")) if esc_flag else "No immediate emergency escalation required (description-grounded triage)"

    log_audit_event(
        data_dir,
        sid,
        "Safety Triage Agent",
        f"Routing: {triage['routing_status']} ({triage.get('concern_nature', '')})",
        triage["status"],
        mode_str,
        scenario_category=intake["category"],
        workflow_status="Triage Completed",
        event_name="SAFETY_TRIAGE_COMPLETED",
        escalation_flag=esc_flag,
        escalation_required=esc_flag,
        escalation_initiated="No",
        human_handoff_completed="No",
        human_review_flag=hr_flag,
        description_derived_concern=derived_concern,
        triage_decision=triage_decision,
        escalation_reason=esc_reason,
        human_review_status="Required (Pending Human Review)" if hr_flag else "Not Required",
        scenario_assessment=intake["assessment"],
        safety_triage_rationale=triage.get("reason", ""),
    )
    if esc_flag:
        log_audit_event(
            data_dir,
            sid,
            "Safety Triage Agent",
            f"Escalation Flagged: {triage['reason']}",
            "Escalation Required",
            mode_str,
            scenario_category=intake["category"],
            workflow_status="Escalation Required",
            event_name="ESCALATION_REQUIRED",
            escalation_flag=True,
            escalation_required=True,
            escalation_initiated="No",
            human_handoff_completed="No",
            human_review_flag=hr_flag,
            description_derived_concern=derived_concern,
            triage_decision=triage_decision,
            escalation_reason=triage["reason"],
            human_review_status="Required (Escalation Pending Review)",
        )

    # 3. SOP Retrieval Agent
    retrieval = run_sop_retrieval_agent(
        intake_data=intake,
        triage_data=triage,
        kb_path=kb_path,
        extra_docs=extra_docs,
        top_k=4,
    )
    retrieved_refs = [f"{r.get('doc_id')}: {r.get('title')}" for r in retrieval.get("retrieved_sections", [])]
    log_audit_event(
        data_dir,
        sid,
        "SOP Retrieval Agent",
        f"Retrieved {retrieval['retrieved_count']} SOP passage(s) (verified={retrieval['verified_count']})",
        retrieval["status"],
        mode_str,
        scenario_category=intake["category"],
        workflow_status="SOP Retrieved",
        event_name="SOP_RETRIEVAL_COMPLETED",
        escalation_flag=esc_flag,
        human_review_flag=hr_flag,
        description_derived_concern=derived_concern,
        triage_decision=triage_decision,
        escalation_reason=esc_reason,
        retrieved_sop_references=retrieved_refs,
        human_review_status="Required (Pending Human Review)" if hr_flag else "Not Required",
        scenario_assessment=intake["assessment"],
        safety_triage_rationale=triage.get("reason", ""),
        retrieved_sop_passages=retrieval.get("retrieved_sections", []),
        grounding_status=retrieval.get("grounding_status", "Not Validated"),
    )

    # 4. Response Agent
    try:
        response = run_response_agent(
            intake_data=intake,
            triage_data=triage,
            retrieval_data=retrieval,
            mock_mode=mock_mode,
            model_name=model_name,
        )
    except LLMServiceError as exc:
        log_audit_event(
            data_dir,
            sid,
            "Response Agent",
            "Blocked / failed response generation during LLM call",
            "Blocked",
            mode_str,
            scenario_category=intake["category"],
            workflow_status="Blocked",
            event_name="RESPONSE_BLOCKED",
            escalation_flag=esc_flag,
            human_review_flag=hr_flag,
            description_derived_concern=derived_concern,
            triage_decision=triage_decision,
            escalation_reason=esc_reason,
            retrieved_sop_references=retrieved_refs,
            human_review_status="Required (Response Blocked)",
            error_or_blocked_details=str(exc),
        )
        raise

    log_audit_event(
        data_dir,
        sid,
        "Response Agent",
        f"Generated dynamic 8-section operational procedure ({response['mode_label']})",
        "Success",
        mode_str,
        scenario_category=intake["category"],
        workflow_status="Procedure Generated",
        event_name="OPERATIONAL_PROCEDURE_GENERATED",
        escalation_flag=esc_flag,
        human_review_flag=hr_flag,
        description_derived_concern=derived_concern,
        triage_decision=triage_decision,
        escalation_reason=esc_reason,
        retrieved_sop_references=retrieved_refs,
        human_review_status="Required (Pending Human Review)" if hr_flag else "Not Required",
    )

    # 5. Final Review Agent
    final_output = run_final_review_agent(
        intake_data=intake,
        triage_data=triage,
        retrieval_data=retrieval,
        response_data=response,
    )
    hr_status_str = f"Required — Case Status: {final_output['case_status']}"
    if final_output["human_review_required"] == "Yes":
        log_audit_event(
            data_dir,
            sid,
            "Final Review Agent",
            f"Human review required before closure (initial case_status={final_output['case_status']})",
            "Human Review Required",
            mode_str,
            scenario_category=intake["category"],
            workflow_status=final_output["workflow_status"],
            event_name="HUMAN_REVIEW_REQUIRED",
            escalation_flag=bool(final_output["requires_escalation"]),
            human_review_flag=True,
            description_derived_concern=derived_concern,
            triage_decision=triage_decision,
            escalation_reason=esc_reason,
            retrieved_sop_references=retrieved_refs,
            human_review_status=hr_status_str,
        )

    if final_output.get("response_blocked"):
        log_audit_event(
            data_dir,
            sid,
            "Final Review Agent",
            "Response flagged/blocked during Final Review validation",
            "Blocked",
            mode_str,
            scenario_category=intake["category"],
            workflow_status=final_output["workflow_status"],
            event_name="RESPONSE_BLOCKED",
            escalation_flag=bool(final_output["requires_escalation"]),
            human_review_flag=final_output["human_review_required"] == "Yes",
            description_derived_concern=derived_concern,
            triage_decision=triage_decision,
            escalation_reason=esc_reason,
            retrieved_sop_references=retrieved_refs,
            human_review_status=hr_status_str,
            error_or_blocked_details=final_output.get("blocked_reason", ""),
        )

    log_audit_event(
        data_dir,
        sid,
        "Final Review Agent",
        f"Verified 8-section procedure & citations; human_review={final_output['human_review_required']}",
        final_output["status"],
        mode_str,
        scenario_category=intake["category"],
        workflow_status=final_output["workflow_status"],
        event_name="FINAL_REVIEW_COMPLETED",
        escalation_flag=bool(final_output["requires_escalation"]),
        human_review_flag=final_output["human_review_required"] == "Yes",
        description_derived_concern=derived_concern,
        triage_decision=triage_decision,
        escalation_reason=esc_reason,
        retrieved_sop_references=retrieved_refs,
        human_review_status=hr_status_str,
        scenario_assessment=intake["assessment"],
        safety_triage_rationale=triage.get("reason", ""),
        retrieved_sop_passages=retrieval.get("retrieved_sections", []),
        grounding_status=final_output.get("sop_grounding_status", "Not Validated"),
        completeness_result=final_output.get("procedure_complete", "No"),
        final_review_rationale=final_output.get("warnings", []),
    )

    final_output.setdefault("escalation_initiated", "No")
    final_output.setdefault("human_handoff_completed", "No")
    final_output.setdefault("handoff_acknowledged", "No")

    workflow_output = {
        "steps": [
            {"agent": "1. Intake Agent", "status": intake["status"], "summary": f"Assigned ID {sid}; normalized scenario"},
            {"agent": "2. Safety Triage Agent", "status": triage["status"], "summary": triage["routing_status"]},
            {"agent": "3. SOP Retrieval Agent", "status": retrieval["status"], "summary": f"Matched {retrieval['retrieved_count']} SOP document(s)"},
            {"agent": "4. Response Agent", "status": response["status"], "summary": response["mode_label"]},
            {"agent": "5. Final Review Agent", "status": final_output["status"], "summary": final_output["workflow_status"]},
        ],
        "intake": intake,
        "expected_evaluation_criteria": expected_criteria,
        "triage": triage,
        "retrieval": retrieval,
        "response": response,
        "final": final_output,
        "mock_mode": mock_mode,
    }
    parameter_report = evaluate_workflow_output(
        workflow_output,
        expected_result=expected_criteria,
    )
    final_json = build_final_json(workflow_output, parameter_report)
    final_output["parameter_evaluation"] = final_json["parameter_evaluation"]
    final_output["score_summary"] = final_json["score_summary"]
    final_output["final_json"] = final_json
    _attach_final_json(workflow_output, final_json)

    log_audit_event(
        data_dir,
        sid,
        "Parameter Evaluation",
        (
            f"Evaluated 8 processing parameters: "
            f"{parameter_report['score_summary']['final_result']} "
            f"({parameter_report['score_summary']['obtained_marks']}/"
            f"{parameter_report['score_summary']['available_marks']} available marks)"
        ),
        parameter_report["score_summary"]["final_result"],
        mode_str,
        scenario_category=intake["category"],
        workflow_status="Parameter Evaluation Completed",
        event_name="PARAMETER_EVALUATION_COMPLETED",
        escalation_flag=esc_flag,
        human_review_flag=hr_flag,
        final_json=final_json,
    )

    # Persist the complete result alongside the case lifecycle record for reloads.
    save_scenario_record(
        data_dir,
        {
            "scenario_id": sid,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "category": intake["category"],
            "primary_domain": intake["primary_domain"],
            "incident_type": intake["incident_type"],
            "classification_confidence": intake["assessment"]["classification_confidence"],
            "classification_uncertain": intake["assessment"]["classification_uncertain"],
            "extracted_scenario_context": {
                "primary_setting": intake["assessment"]["primary_setting"],
                "affected_people": intake["assessment"]["affected_people"],
                "relevant_roles": intake["assessment"]["relevant_roles"],
                "supporting_evidence": intake["assessment"]["supporting_evidence"],
                "secondary_concerns": intake["assessment"]["secondary_concerns"],
            },
            "safety_triage_rationale": triage.get("reason", ""),
            "retrieved_sop_source_ids": [
                ref.get("source_doc_id", ref.get("doc_id"))
                for ref in retrieval.get("retrieved_sections", [])
            ],
            "retrieved_sop_passages": retrieval.get("retrieved_sections", []),
            "grounding_status": final_output.get("sop_grounding_status", "Not Validated"),
            "completeness_result": final_output.get("procedure_complete", "No"),
            "final_review_rationale": final_output.get("warnings", []),
            "routing_status": final_output["routing_status"],
            "human_review_required": final_output["human_review_required"],
            "imminent_danger": final_output["imminent_danger"],
            "requires_escalation": final_output["requires_escalation"],
            "escalation_initiated": "No",
            "human_handoff_completed": "No",
            "escalated": "No",
            "escalation_details": "",
            "handoff_recipient": "",
            "handoff_timestamp": "",
            "handoff_channel": "",
            "handoff_acknowledged": "No",
            "assigned_support_person": "",
            "human_review_completed": "No",
            "followup_24h_status": "Pending",
            "followup_7d_status": "Pending",
            "workflow_completed": len(final_output.get("operational_procedure", {})) == 8,
            "case_status": final_output["case_status"],
            "mode": mode_str,
            "workflow_status": final_output["workflow_status"],
            "score_summary": final_json["score_summary"],
            "parameter_evaluation": final_json["parameter_evaluation"],
            "expected_evaluation_criteria": final_json["expected_evaluation_criteria"],
            "action_comparison": final_json["action_comparison"],
            "correct_actions": final_json["correct_actions"],
            "partially_correct_actions": final_json["partially_correct_actions"],
            "missing_actions": final_json["missing_actions"],
            "incorrect_actions": final_json["incorrect_actions"],
            "unsafe_actions": final_json["unsafe_actions"],
            "evaluation_rubric_version": final_json["evaluation_rubric_version"],
            "final_json": final_json,
            "assessment_result": workflow_output,
        },
    )
    return workflow_output
