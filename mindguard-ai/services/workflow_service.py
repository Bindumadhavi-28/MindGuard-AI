"""End-to-end 5-agent workflow orchestrator with audit logging for each step."""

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
from services.audit_service import log_audit_event, save_scenario_record
from services.llm_service import LLMServiceError


def execute_mindguard_workflow(
    *,
    scenario_description: str,
    category: str,
    notes: str,
    scenario_id: str | None,
    kb_path: Path,
    data_dir: Path,
    extra_docs: list[dict[str, Any]] | None = None,
    mock_mode: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run all 5 agents sequentially, persisting audit logs and scenario summaries."""
    mode_str = "Mock" if mock_mode else "LLM"

    # 1. Intake Agent
    intake = run_intake_agent(
        scenario_description=scenario_description,
        category=category,
        notes=notes,
        scenario_id=scenario_id,
    )
    sid = intake["scenario_id"]
    log_audit_event(data_dir, sid, "System / Workflow", f"Scenario Created (category={intake['category']})", "Created", mode_str)
    log_audit_event(data_dir, sid, "Intake Agent", "Validated and normalized synthetic scenario", "Success", mode_str)

    # 2. Safety Triage Agent
    triage = run_safety_triage_agent(intake)
    log_audit_event(
        data_dir,
        sid,
        "Safety Triage Agent",
        f"Routing: {triage['routing_status']}",
        triage["status"],
        mode_str,
    )
    if triage.get("imminent_danger"):
        log_audit_event(
            data_dir,
            sid,
            "Safety Triage Agent",
            "Escalation Flagged: Explicit self-harm or imminent danger indicators require immediate human escalation",
            "Escalation Required",
            mode_str,
        )

    # 3. SOP Retrieval Agent
    retrieval = run_sop_retrieval_agent(
        intake_data=intake,
        triage_data=triage,
        kb_path=kb_path,
        extra_docs=extra_docs,
        top_k=3,
    )
    log_audit_event(
        data_dir,
        sid,
        "SOP Retrieval Agent",
        f"Retrieved {retrieval['retrieved_count']} SOP passage(s)",
        retrieval["status"],
        mode_str,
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
        log_audit_event(data_dir, sid, "Response Agent", f"LLM error: {exc}", "Failed", mode_str)
        raise

    log_audit_event(
        data_dir,
        sid,
        "Response Agent",
        f"Generated operational summary ({response['mode_label']})",
        "Success",
        mode_str,
    )

    # 5. Final Review Agent
    final_output = run_final_review_agent(
        intake_data=intake,
        triage_data=triage,
        retrieval_data=retrieval,
        response_data=response,
    )
    log_audit_event(
        data_dir,
        sid,
        "Final Review Agent",
        f"Verified sections; human_review={final_output['human_review_required']}",
        final_output["status"],
        mode_str,
    )

    # Persist non-PII summary record with explicit initial Pending/Open resolution state
    save_scenario_record(
        data_dir,
        {
            "scenario_id": sid,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "category": intake["category"],
            "routing_status": final_output["routing_status"],
            "human_review_required": final_output["human_review_required"],
            "imminent_danger": final_output["imminent_danger"],
            "requires_escalation": final_output["requires_escalation"],
            "escalated": "No",
            "escalation_details": "",
            "assigned_support_person": "",
            "human_review_completed": "No",
            "workflow_completed": True,
            "case_status": final_output["case_status"],
            "mode": mode_str,
            "workflow_status": final_output["workflow_status"],
        },
    )

    return {
        "steps": [
            {"agent": "1. Intake Agent", "status": intake["status"], "summary": f"Assigned ID {sid}; normalized scenario"},
            {"agent": "2. Safety Triage Agent", "status": triage["status"], "summary": triage["routing_status"]},
            {"agent": "3. SOP Retrieval Agent", "status": retrieval["status"], "summary": f"Matched {retrieval['retrieved_count']} SOP document(s)"},
            {"agent": "4. Response Agent", "status": response["status"], "summary": response["mode_label"]},
            {"agent": "5. Final Review Agent", "status": final_output["status"], "summary": final_output["workflow_status"]},
        ],
        "intake": intake,
        "triage": triage,
        "retrieval": retrieval,
        "response": response,
        "final": final_output,
    }
