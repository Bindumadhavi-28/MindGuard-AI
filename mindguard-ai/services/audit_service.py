"""Audit logging and scenario persistence service using Python `logging` + structured JSON/CSV."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import pandas as pd

from agents.final_review_agent import validate_case_resolution


@contextmanager
def _json_file_lock(path: Path) -> Generator[None, None, None]:
    """Serialize JSON read-modify-write operations across processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with lock_path.open("a+b") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _get_logger(data_dir: Path) -> logging.Logger:
    """Configure a dedicated Python logger writing structured audit lines to disk."""
    data_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"mindguard.audit.{data_dir.resolve()}")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(data_dir / "mindguard_audit.log", encoding="utf-8")
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logging.getLogger(__name__).warning(
            "Unable to read JSON records from %s: %s", path, exc
        )
        return []
    if not isinstance(records, list):
        logging.getLogger(__name__).warning(
            "Ignoring JSON records in %s because the top-level value is not a list.",
            path,
        )
        return []
    valid_records = [record for record in records if isinstance(record, dict)]
    if len(valid_records) != len(records):
        logging.getLogger(__name__).warning(
            "Ignoring malformed non-object entries in JSON records from %s.", path
        )
    return valid_records


def _write_json_list(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_name = temp_file.name
            json.dump(items, temp_file, indent=2)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def ensure_scenario_id_available(data_dir: Path, scenario_id: str) -> None:
    """Reject duplicate or ambiguous IDs before workflow events are written."""
    scenarios_path = data_dir / "scenarios.json"
    with _json_file_lock(scenarios_path):
        matches = [
            item for item in _read_json_list(scenarios_path)
            if item.get("scenario_id") == scenario_id
        ]
    if matches:
        raise ValueError(f"Scenario ID '{scenario_id}' already exists; IDs must be unique.")


def log_audit_event(
    data_dir: Path,
    scenario_id: str,
    agent_name: str,
    action: str,
    execution_status: str,
    mode: str,
    *,
    scenario_category: str = "",
    workflow_status: str = "",
    event_name: str = "",
    escalation_flag: bool = False,
    escalation_required: bool | None = None,
    escalation_initiated: str = "Not Recorded",
    human_handoff_completed: str = "Not Recorded",
    handoff_recipient: str = "",
    handoff_timestamp: str = "",
    handoff_channel: str = "",
    handoff_acknowledged: str = "No",
    handoff_documentation: str = "",
    human_review_flag: bool = False,
    error_or_blocked_details: str | None = None,
    description_derived_concern: str = "",
    triage_decision: str = "",
    escalation_reason: str = "",
    retrieved_sop_references: list[str] | None = None,
    human_review_status: str = "",
    scenario_assessment: dict[str, Any] | None = None,
    safety_triage_rationale: str = "",
    retrieved_sop_passages: list[dict[str, Any]] | None = None,
    grounding_status: str = "",
    completeness_result: str = "",
    final_review_rationale: list[str] | None = None,
    final_json: dict[str, Any] | None = None,
    reviewer_identity: str = "",
    resolution_documentation: str = "",
) -> dict[str, Any]:
    """Append one structured JSON audit event to `data/audit_logs.json` and Python log file."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    record = {
        "scenario_id": scenario_id,
        "timestamp": timestamp,
        "scenario_category": scenario_category,
        "workflow_status": workflow_status,
        "agent_name": agent_name,
        "event_name": event_name or execution_status.upper().replace(" ", "_"),
        "execution_status": execution_status,
        "escalation_flag": bool(escalation_flag),
        "escalation_required": bool(
            escalation_flag if escalation_required is None else escalation_required
        ),
        "escalation_initiated": escalation_initiated,
        "human_handoff_completed": human_handoff_completed,
        "handoff_recipient": handoff_recipient,
        "handoff_timestamp": handoff_timestamp,
        "handoff_channel": handoff_channel,
        "handoff_acknowledged": handoff_acknowledged,
        "handoff_documentation": handoff_documentation,
        "human_review_flag": bool(human_review_flag),
        "human_review_status": human_review_status or ("Required" if human_review_flag else "Not Yet Evaluated"),
        "description_derived_concern": description_derived_concern,
        "triage_decision": triage_decision,
        "escalation_reason": escalation_reason,
        "retrieved_sop_references": list(retrieved_sop_references or []),
        "scenario_assessment": scenario_assessment or {},
        "safety_triage_rationale": safety_triage_rationale,
        "retrieved_sop_passages": list(retrieved_sop_passages or []),
        "grounding_status": grounding_status,
        "completeness_result": completeness_result,
        "final_review_rationale": list(final_review_rationale or []),
        "reviewer_identity": reviewer_identity,
        "resolution_documentation": resolution_documentation,
        "error_or_blocked_details": error_or_blocked_details,
        "action": action,
        "mode": mode,
    }
    if final_json is not None:
        record["final_json"] = final_json
    audit_path = data_dir / "audit_logs.json"
    with _json_file_lock(audit_path):
        events = _read_json_list(audit_path)
        events.append(record)
        _write_json_list(audit_path, events)

    logger = _get_logger(data_dir)
    logger.info(
        "scenario_id=%s | event=%s | category=%s | agent=%s | status=%s | escalation=%s | review=%s | mode=%s | action=%s",
        scenario_id,
        record["event_name"],
        scenario_category or "-",
        agent_name,
        execution_status,
        record["escalation_flag"],
        record["human_review_flag"],
        mode,
        action,
    )
    # Close file handlers after flushing so Windows temp directories release locks cleanly
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)
    return record


def save_scenario_record(data_dir: Path, record: dict[str, Any]) -> None:
    """Persist one completed scenario record and its available assessment result."""
    scenarios_path = data_dir / "scenarios.json"
    with _json_file_lock(scenarios_path):
        items = _read_json_list(scenarios_path)
        if any(item.get("scenario_id") == record.get("scenario_id") for item in items):
            raise ValueError(f"Scenario ID '{record.get('scenario_id')}' already exists.")
        record.setdefault("resolution_schema_version", 3)
        items.append(record)
        _write_json_list(scenarios_path, items)


def persist_refreshed_evaluation(
    data_dir: Path,
    workflow_output: dict[str, Any],
    final_json: dict[str, Any],
) -> bool:
    """Replace a stale score report while preserving the original assessment record."""
    scenario_id = str(final_json.get("scenario_id") or workflow_output.get("scenario_id") or "")
    if not scenario_id:
        raise ValueError("Cannot persist a refreshed evaluation without a scenario ID.")

    scenarios_path = data_dir / "scenarios.json"
    with _json_file_lock(scenarios_path):
        items = _read_json_list(scenarios_path)
        matches = [item for item in items if item.get("scenario_id") == scenario_id]
        if not matches:
            return False
        if len(matches) != 1:
            raise ValueError(f"Scenario ID '{scenario_id}' is ambiguous; no evaluation was updated.")

        record = matches[0]
        old_final_json = record.get("final_json")
        if not isinstance(old_final_json, dict):
            old_result = record.get("assessment_result")
            old_final_json = old_result.get("final_json") if isinstance(old_result, dict) else None
        if isinstance(old_final_json, dict):
            history = record.setdefault("evaluation_history", [])
            if not isinstance(history, list):
                raise ValueError(f"Scenario '{scenario_id}' has malformed evaluation history.")
            history.append(
                {
                    "preserved_at": datetime.now(timezone.utc).isoformat(),
                    "evaluation_rubric_version": old_final_json.get("evaluation_rubric_version"),
                    "legacy_final_json": old_final_json,
                }
            )

        summary = final_json.get("score_summary") or {}
        record.update(
            {
                "assessment_result": workflow_output,
                "final_json": final_json,
                "evaluation_rubric_version": final_json.get("evaluation_rubric_version"),
                "expected_evaluation_criteria": final_json.get("expected_evaluation_criteria"),
                "parameter_evaluation": final_json.get("parameter_evaluation"),
                "score_summary": summary,
                "action_comparison": final_json.get("action_comparison", []),
                "correct_actions": final_json.get("correct_actions", []),
                "partially_correct_actions": final_json.get("partially_correct_actions", []),
                "missing_actions": final_json.get("missing_actions", []),
                "incorrect_actions": final_json.get("incorrect_actions", []),
                "unsafe_actions": final_json.get("unsafe_actions", []),
            }
        )
        _write_json_list(items=items, path=scenarios_path)

    intake = workflow_output.get("intake") or {}
    triage = workflow_output.get("triage") or {}
    retrieval = workflow_output.get("retrieval") or {}
    log_audit_event(
        data_dir,
        scenario_id,
        "Parameter Evaluation",
        "Refreshed stale evaluation from persisted five-agent results",
        "Success",
        str(record.get("mode") or "Mock"),
        scenario_category=str(record.get("category") or ""),
        workflow_status="Parameter Evaluation Refreshed",
        event_name="PARAMETER_EVALUATION_COMPLETED",
        escalation_flag=bool(triage.get("escalation_required") or triage.get("imminent_danger")),
        escalation_required=bool(triage.get("escalation_required") or triage.get("imminent_danger")),
        human_review_flag=bool(triage.get("human_review_required")),
        scenario_assessment=intake.get("assessment") or {},
        retrieved_sop_references=list(retrieval.get("sop_references") or []),
        final_json=final_json,
    )
    return True


def update_case_resolution(
    data_dir: Path,
    *,
    scenario_id: str,
    escalated: str,
    escalation_details: str,
    assigned_support_person: str,
    human_review_completed: str,
    requested_status: str = "Resolved",
    followup_24h_status: str | None = None,
    followup_7d_status: str | None = None,
    reviewer_identity: str = "",
    reviewer_authority: str = "",
    review_documentation: str = "",
    resolution_documentation: str = "",
    escalation_initiated: str | None = None,
    human_handoff_completed: str | None = None,
    handoff_recipient: str = "",
    handoff_timestamp: str = "",
    handoff_channel: str = "",
    handoff_acknowledged: str | None = None,
    mode: str = "Mock",
) -> dict[str, Any]:
    """Validate and update a scenario's resolution state and follow-up tracking in backend storage."""
    scenarios_path = data_dir / "scenarios.json"
    with _json_file_lock(scenarios_path):
        items = _read_json_list(scenarios_path)
        matches = [item for item in items if item.get("scenario_id") == scenario_id]
        if not matches:
            raise ValueError(f"Scenario '{scenario_id}' not found.")
        if len(matches) != 1:
            raise ValueError(f"Scenario ID '{scenario_id}' is ambiguous; no record was updated.")
        target = matches[0]
        requires_escalation = bool(target.get("requires_escalation") or target.get("imminent_danger"))
        workflow_completed = bool(target.get("workflow_completed", True))
        scenario_category = str(target.get("category", ""))
        previous_initiation = str(target.get("escalation_initiated", "Not Recorded"))
        previous_handoff = str(target.get("human_handoff_completed", "Not Recorded"))
        f24_clean = (followup_24h_status or target.get("followup_24h_status") or "Pending").strip()
        f7_clean = (followup_7d_status or target.get("followup_7d_status") or "Pending").strip()
        escalation_details_clean = (escalation_details or target.get("escalation_details") or "").strip()
        initiation_clean = (
            escalation_initiated or target.get("escalation_initiated") or "Not Recorded"
        ).strip()
        handoff_clean = (
            human_handoff_completed or target.get("human_handoff_completed") or "Not Recorded"
        ).strip()
        handoff_recipient_clean = (
            handoff_recipient or target.get("handoff_recipient") or ""
        ).strip()
        handoff_timestamp_clean = (
            handoff_timestamp or target.get("handoff_timestamp") or ""
        ).strip()
        handoff_channel_clean = (
            handoff_channel or target.get("handoff_channel") or ""
        ).strip()
        acknowledgement_clean = (
            handoff_acknowledged or target.get("handoff_acknowledged") or "No"
        ).strip()
        reviewer_clean = (reviewer_identity or target.get("reviewer_identity") or "").strip()
        authority_clean = (reviewer_authority or target.get("reviewer_authority") or "").strip()
        review_doc_clean = (review_documentation or target.get("review_documentation") or "").strip()
        resolution_doc_clean = (
            resolution_documentation or target.get("resolution_documentation") or ""
        ).strip()
        validation = validate_case_resolution(
            requires_escalation=requires_escalation,
            escalated=escalated,
            escalation_details=escalation_details_clean,
            assigned_support_person=assigned_support_person,
            human_review_completed=human_review_completed,
            workflow_completed=workflow_completed,
            requested_status=requested_status,
            followup_24h_status=f24_clean,
            followup_7d_status=f7_clean,
            reviewer_identity=reviewer_clean,
            reviewer_authority=authority_clean,
            review_documentation=review_doc_clean,
            resolution_documentation=resolution_doc_clean,
            escalation_initiated=initiation_clean,
            human_handoff_completed=handoff_clean,
            handoff_recipient=handoff_recipient_clean,
            handoff_timestamp=handoff_timestamp_clean,
            handoff_channel=handoff_channel_clean,
            handoff_acknowledged=acknowledgement_clean,
        )
        initiation_accepted = validation["escalation_initiated"]
        handoff_accepted = validation["human_handoff_completed"]
        initiation_rejected = initiation_clean.casefold() == "yes" and initiation_accepted != "Yes"
        handoff_rejected = handoff_clean.casefold() == "yes" and handoff_accepted != "Yes"
        target.update(
            {
                "resolution_schema_version": 3,
                "escalation_initiated": initiation_accepted,
                "human_handoff_completed": handoff_accepted,
                "escalated": "Yes" if handoff_accepted == "Yes" else "No",
                "escalation_details": escalation_details_clean,
                "handoff_recipient": handoff_recipient_clean,
                "handoff_timestamp": handoff_timestamp_clean,
                "handoff_channel": handoff_channel_clean,
                "handoff_acknowledged": acknowledgement_clean,
                "assigned_support_person": (assigned_support_person or "").strip(),
                "human_review_completed": (human_review_completed or "No").strip().capitalize(),
                "followup_24h_status": f24_clean,
                "followup_7d_status": f7_clean,
                "reviewer_identity": reviewer_clean,
                "reviewer_authority": authority_clean,
                "review_documentation": review_doc_clean,
                "resolution_documentation": resolution_doc_clean,
                "case_status": validation["case_status"],
                "validation_errors": validation["validation_errors"],
            }
        )
        _write_json_list(scenarios_path, items)

    esc_bool = requires_escalation or target["escalation_initiated"] == "Yes" or target["human_handoff_completed"] == "Yes"
    review_bool = target.get("human_review_required", "Yes") == "Yes"
    followup_note = f"24h={f24_clean}, 7d={f7_clean}"

    if target["escalation_initiated"] == "Yes" and previous_initiation != "Yes":
        log_audit_event(
            data_dir,
            scenario_id,
            "Escalation Handler",
            f"Escalation initiated; handoff completion is {target['human_handoff_completed']}.",
            "Initiated",
            mode,
            scenario_category=scenario_category,
            workflow_status=validation["case_status"],
            event_name="ESCALATION_INITIATED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            handoff_documentation=escalation_details_clean,
            human_review_flag=review_bool,
            human_review_status=f"Escalation initiated; handoff pending — {validation['case_status']} ({followup_note})",
        )

    if handoff_rejected:
        log_audit_event(
            data_dir,
            scenario_id,
            "Escalation Handler",
            "Human handoff completion was not recorded because its evidence was incomplete or invalid.",
            "Rejected",
            mode,
            scenario_category=scenario_category,
            workflow_status=validation["case_status"],
            event_name="HUMAN_HANDOFF_REJECTED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            handoff_recipient=handoff_recipient_clean,
            handoff_timestamp=handoff_timestamp_clean,
            handoff_channel=handoff_channel_clean,
            handoff_acknowledged=acknowledgement_clean,
            handoff_documentation=escalation_details_clean,
            human_review_flag=review_bool,
            error_or_blocked_details="; ".join(validation["handoff_validation_errors"]),
            human_review_status=f"Handoff completion rejected — {validation['case_status']}",
        )

    if target["human_handoff_completed"] == "Yes" and previous_handoff != "Yes":
        log_audit_event(
            data_dir,
            scenario_id,
            "Escalation Handler",
            f"Human handoff completion recorded and documentation validated for {handoff_recipient_clean}.",
            "Completed",
            mode,
            scenario_category=scenario_category,
            workflow_status=validation["case_status"],
            event_name="HUMAN_HANDOFF_COMPLETED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            handoff_recipient=handoff_recipient_clean,
            handoff_timestamp=handoff_timestamp_clean,
            handoff_channel=handoff_channel_clean,
            handoff_acknowledged=acknowledgement_clean,
            handoff_documentation=escalation_details_clean,
            human_review_flag=review_bool,
            human_review_status=f"Human handoff completed — {validation['case_status']}",
        )

    if requested_status == "Resolved" and not validation["valid_for_closure"]:
        missing_txt = "; ".join(validation["validation_errors"])
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Blocked closure to Resolved; status kept as {validation['case_status']} ({'; '.join(validation['missing_fields'])})",
            "Blocked",
            mode,
            scenario_category=scenario_category,
            workflow_status=validation["case_status"],
            event_name="RESPONSE_BLOCKED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            human_review_flag=review_bool,
            human_review_status=f"Blocked Closure — {validation['case_status']} ({followup_note})",
            error_or_blocked_details=missing_txt,
        )
    elif validation["case_status"] == "Resolved":
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Case Closed as Resolved (support_person={target['assigned_support_person']}, human_review=Yes, {followup_note})",
            "Closed",
            mode,
            scenario_category=scenario_category,
            workflow_status="Resolved",
            event_name="CASE_CLOSED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            handoff_recipient=handoff_recipient_clean,
            handoff_timestamp=handoff_timestamp_clean,
            handoff_channel=handoff_channel_clean,
            handoff_acknowledged=acknowledgement_clean,
            human_review_flag=review_bool,
            human_review_status=f"Closed — Resolved ({followup_note})",
            reviewer_identity=reviewer_clean,
            resolution_documentation=resolution_doc_clean,
        )
    else:
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Updated case_status={validation['case_status']} (escalated={target['escalated']}, review={target['human_review_completed']}, {followup_note})",
            "Success",
            mode,
            scenario_category=scenario_category,
            workflow_status=validation["case_status"],
            event_name="HUMAN_REVIEW_REQUIRED",
            escalation_flag=esc_bool,
            escalation_required=requires_escalation,
            escalation_initiated=target["escalation_initiated"],
            human_handoff_completed=target["human_handoff_completed"],
            human_review_flag=review_bool,
            human_review_status=f"Updated — {validation['case_status']} ({followup_note})",
        )

    return {
        "record": target,
        "validation": validation,
        "escalation_initiation_rejected": initiation_rejected,
        "handoff_completion_rejected": handoff_rejected,
    }


def load_scenarios(data_dir: Path) -> list[dict[str, Any]]:
    """Return all recorded scenario summaries with backend resolution validation enforced."""
    items = _read_json_list(data_dir / "scenarios.json")
    for item in items:
        schema_version = int(item.get("resolution_schema_version", 1) or 1)
        item.setdefault("followup_24h_status", "Pending")
        item.setdefault("followup_7d_status", "Pending")
        if "escalation_initiated" not in item:
            item["escalation_initiated"] = "Not Recorded"
        if "human_handoff_completed" not in item:
            item["human_handoff_completed"] = (
                "Not Recorded" if str(item.get("escalated", "No")).casefold() == "yes" else "No"
            )
        item.setdefault("handoff_recipient", "")
        item.setdefault("handoff_timestamp", "")
        item.setdefault("handoff_channel", "")
        item.setdefault("handoff_acknowledged", "No")
        if schema_version < 3 and item.get("case_status") == "Resolved":
            continue
        validation = validate_case_resolution(
            requires_escalation=bool(item.get("requires_escalation") or item.get("imminent_danger")),
            escalated=str(item.get("escalated", "No")),
            escalation_details=str(item.get("escalation_details", "")),
            assigned_support_person=str(item.get("assigned_support_person", "")),
            human_review_completed=str(item.get("human_review_completed", "No")),
            workflow_completed=bool(item.get("workflow_completed", True)),
            requested_status=str(item.get("case_status", "Pending")),
            followup_24h_status=str(item.get("followup_24h_status", "Pending")),
            followup_7d_status=str(item.get("followup_7d_status", "Pending")),
            reviewer_identity=str(item.get("reviewer_identity", "")),
            reviewer_authority=str(item.get("reviewer_authority", "")),
            review_documentation=str(item.get("review_documentation", "")),
            resolution_documentation=str(item.get("resolution_documentation", "")),
            escalation_initiated=str(item.get("escalation_initiated", "Not Recorded")),
            human_handoff_completed=str(item.get("human_handoff_completed", "Not Recorded")),
            handoff_recipient=str(item.get("handoff_recipient", "")),
            handoff_timestamp=str(item.get("handoff_timestamp", "")),
            handoff_channel=str(item.get("handoff_channel", "")),
            handoff_acknowledged=str(item.get("handoff_acknowledged", "No")),
        )
        item["case_status"] = validation["case_status"]
    return items


def scenarios_dataframe(data_dir: Path) -> pd.DataFrame:
    """Return case tracking summaries with follow-up and status fields for dashboard filtering."""
    columns = [
        "Scenario ID",
        "Timestamp",
        "Category",
        "Case Status",
        "Escalation Status",
        "Escalation Required",
        "Escalation Initiated",
        "Human Handoff Completed",
        "Handoff Recipient",
        "Handoff Timestamp",
        "Handoff Channel",
        "Handoff Acknowledged",
        "Handoff Documentation",
        "Support Person",
        "Human Review",
        "24h Follow-Up",
        "7d Follow-Up",
        "Completed",
        "Mode",
    ]
    items = load_scenarios(data_dir)
    if not items:
        return pd.DataFrame(columns=columns)
    rows = []
    for s in items:
        status_val = s.get("case_status", "Pending")
        is_required = bool(s.get("requires_escalation") or s.get("imminent_danger"))
        initiated = s.get("escalation_initiated", "Not Recorded")
        handoff_completed = s.get("human_handoff_completed", "Not Recorded")
        escalation_status = (
            "Human Handoff Completed"
            if handoff_completed == "Yes"
            else (
                "Escalation Initiated — Handoff Pending"
                if initiated == "Yes"
                else "Required — Not Initiated"
                if is_required
                else "Not Required"
            )
        )
        rows.append(
            {
                "Scenario ID": s.get("scenario_id", ""),
                "Timestamp": s.get("timestamp", ""),
                "Category": s.get("category", ""),
                "Case Status": status_val,
                "Escalation Status": escalation_status,
                "Escalation Required": "Yes" if is_required else "No",
                "Escalation Initiated": initiated,
                "Human Handoff Completed": handoff_completed,
                "Support Person": s.get("assigned_support_person") or "Unassigned",
                "Human Review": s.get("human_review_completed", "No"),
                "24h Follow-Up": s.get("followup_24h_status", "Pending"),
                "7d Follow-Up": s.get("followup_7d_status", "Pending"),
                "Completed": "Yes" if status_val == "Resolved" else "No",
                "Mode": s.get("mode", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def load_audit_logs(data_dir: Path) -> list[dict[str, Any]]:
    """Return all recorded audit events (preserving legacy records transparently)."""
    return _read_json_list(data_dir / "audit_logs.json")


def load_saved_assessment_result(scenario_id: str) -> dict[str, Any] | None:
    """Load a persisted assessment by ID, preferring the most complete saved JSON."""
    configured_data_dir = os.getenv("MINDGUARD_DATA_DIR")
    data_dir = (
        Path(configured_data_dir)
        if configured_data_dir
        else Path(__file__).resolve().parents[1] / "data"
    )
    saved_result: dict[str, Any] | None = None
    saved_scenario: dict[str, Any] | None = None
    final_json_candidates: list[dict[str, Any]] = []
    for scenario in _read_json_list(data_dir / "scenarios.json"):
        if scenario.get("scenario_id") != scenario_id:
            continue
        saved_scenario = scenario
        result = scenario.get("assessment_result")
        if isinstance(result, dict):
            saved_result = result
            result_json = result.get("final_json")
            if isinstance(result_json, dict):
                final_json_candidates.append(result_json)
        final_json = scenario.get("final_json")
        if isinstance(final_json, dict):
            final_json_candidates.append(final_json)
        break

    matching_audit_events = [
        event
        for event in load_audit_logs(data_dir)
        if event.get("scenario_id") == scenario_id
    ]
    for event in reversed(matching_audit_events):
        if (
            event.get("event_name") == "PARAMETER_EVALUATION_COMPLETED"
            and isinstance(event.get("final_json"), dict)
        ):
            final_json_candidates.append(event["final_json"])
            break

    complete_final_json = next(
        (
            candidate
            for candidate in final_json_candidates
            if isinstance(candidate.get("parameter_evaluation"), list)
            and isinstance(candidate.get("score_summary"), dict)
        ),
        None,
    )
    selected_final_json = complete_final_json or next(iter(final_json_candidates), None)
    if saved_result is not None:
        saved_result = dict(saved_result)
        if selected_final_json is not None:
            saved_result["final_json"] = selected_final_json
        return saved_result
    if saved_scenario is not None:
        saved_scenario = dict(saved_scenario)
        if selected_final_json is not None:
            saved_scenario["final_json"] = selected_final_json
            if not isinstance(saved_scenario.get("assessment_result"), dict):
                saved_scenario["saved_final_json_only"] = True
        if matching_audit_events:
            saved_scenario["audit_events"] = matching_audit_events
        return saved_scenario
    if selected_final_json is not None:
        return {
            "scenario_id": scenario_id,
            "final_json": selected_final_json,
            "saved_final_json_only": True,
        }
    if matching_audit_events:
        return {
            "scenario_id": scenario_id,
            "audit_events": matching_audit_events,
        }
    return None


def audit_logs_dataframe(data_dir: Path) -> pd.DataFrame:
    """Return structured audit logs as a clean Pandas DataFrame (supports both legacy & v2 entries)."""
    columns = [
        "Timestamp",
        "Scenario ID",
        "Scenario Category",
        "Event Name",
        "Agent Name",
        "Execution Status",
        "Workflow Status",
        "Triage Decision",
        "Escalation Flag",
        "Escalation Required",
        "Escalation Initiated",
        "Human Handoff Completed",
        "Human Review Status",
        "Retrieved SOP References",
        "Mode",
        "Action Performed",
        "Error / Blocked Details",
    ]
    events = load_audit_logs(data_dir)
    if not events:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            "Timestamp": e.get("timestamp", ""),
            "Scenario ID": e.get("scenario_id", ""),
            "Scenario Category": e.get("scenario_category", ""),
            "Event Name": e.get("event_name", ""),
            "Agent Name": e.get("agent_name", ""),
            "Execution Status": e.get("execution_status", ""),
            "Workflow Status": e.get("workflow_status", ""),
            "Triage Decision": e.get("triage_decision", ""),
            "Escalation Flag": bool(e.get("escalation_flag", False)),
            "Escalation Required": bool(
                e.get("escalation_required", e.get("escalation_flag", False))
            ),
            "Escalation Initiated": e.get("escalation_initiated", "Not Recorded"),
            "Human Handoff Completed": e.get("human_handoff_completed", "Not Recorded"),
            "Handoff Recipient": e.get("handoff_recipient", ""),
            "Handoff Timestamp": e.get("handoff_timestamp", ""),
            "Handoff Channel": e.get("handoff_channel", ""),
            "Handoff Acknowledged": e.get("handoff_acknowledged", "No"),
            "Handoff Documentation": e.get("handoff_documentation", ""),
            "Human Review Status": e.get("human_review_status") or ("Required" if e.get("human_review_flag") else ""),
            "Retrieved SOP References": ", ".join(e.get("retrieved_sop_references") or []),
            "Mode": e.get("mode", ""),
            "Action Performed": e.get("action", ""),
            "Error / Blocked Details": e.get("error_or_blocked_details") or "",
        }
        for e in events
    ]
    return pd.DataFrame(rows, columns=columns)
