"""Audit logging and scenario persistence service using Python `logging` + JSON/CSV."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from agents.final_review_agent import validate_case_resolution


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
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_list(path: Path, items: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2), encoding="utf-8")


def log_audit_event(
    data_dir: Path,
    scenario_id: str,
    agent_name: str,
    action: str,
    execution_status: str,
    mode: str,
) -> dict[str, Any]:
    """Append one structured audit event to `data/audit_logs.json` and Python log file."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    record = {
        "timestamp": timestamp,
        "scenario_id": scenario_id,
        "agent_name": agent_name,
        "action": action,
        "execution_status": execution_status,
        "mode": mode,
    }
    audit_path = data_dir / "audit_logs.json"
    events = _read_json_list(audit_path)
    events.append(record)
    _write_json_list(audit_path, events)

    logger = _get_logger(data_dir)
    logger.info(
        "scenario_id=%s | agent=%s | status=%s | mode=%s | action=%s",
        scenario_id,
        agent_name,
        execution_status,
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
    """Persist one completed scenario record (without storing personal PII)."""
    scenarios_path = data_dir / "scenarios.json"
    items = _read_json_list(scenarios_path)
    items.append(record)
    _write_json_list(scenarios_path, items)


def update_case_resolution(
    data_dir: Path,
    *,
    scenario_id: str,
    escalated: str,
    escalation_details: str,
    assigned_support_person: str,
    human_review_completed: str,
    requested_status: str = "Resolved",
    mode: str = "Mock",
) -> dict[str, Any]:
    """Validate and update a scenario's resolution state in backend storage."""
    scenarios_path = data_dir / "scenarios.json"
    items = _read_json_list(scenarios_path)
    target = next((item for item in items if item.get("scenario_id") == scenario_id), None)
    if target is None:
        raise ValueError(f"Scenario '{scenario_id}' not found.")

    requires_escalation = bool(target.get("requires_escalation") or target.get("imminent_danger"))
    workflow_completed = bool(target.get("workflow_completed", True))

    validation = validate_case_resolution(
        requires_escalation=requires_escalation,
        escalated=escalated,
        escalation_details=escalation_details,
        assigned_support_person=assigned_support_person,
        human_review_completed=human_review_completed,
        workflow_completed=workflow_completed,
        requested_status=requested_status,
    )

    target["escalated"] = (escalated or "No").strip().capitalize()
    target["escalation_details"] = (escalation_details or "").strip()
    target["assigned_support_person"] = (assigned_support_person or "").strip()
    target["human_review_completed"] = (human_review_completed or "No").strip().capitalize()
    target["case_status"] = validation["case_status"]
    target["validation_errors"] = validation["validation_errors"]
    _write_json_list(scenarios_path, items)

    if target["escalated"] == "Yes":
        log_audit_event(
            data_dir,
            scenario_id,
            "Escalation Handler",
            f"Escalation Event recorded (support_person={target['assigned_support_person'] or 'Unassigned'})",
            "Escalated",
            mode,
        )

    if requested_status == "Resolved" and not validation["valid_for_closure"]:
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Blocked closure to Resolved; status kept as {validation['case_status']} ({'; '.join(validation['missing_fields'])})",
            "Blocked",
            mode,
        )
    elif validation["case_status"] == "Resolved":
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Case Closed as Resolved (support_person={target['assigned_support_person']}, human_review=Yes)",
            "Closed",
            mode,
        )
    else:
        log_audit_event(
            data_dir,
            scenario_id,
            "Resolution Validator",
            f"Updated case_status={validation['case_status']} (escalated={target['escalated']}, review={target['human_review_completed']})",
            "Success",
            mode,
        )

    return {
        "record": target,
        "validation": validation,
    }


def load_scenarios(data_dir: Path) -> list[dict[str, Any]]:
    """Return all recorded scenario summaries with backend resolution validation enforced."""
    items = _read_json_list(data_dir / "scenarios.json")
    for item in items:
        validation = validate_case_resolution(
            requires_escalation=bool(item.get("requires_escalation") or item.get("imminent_danger")),
            escalated=str(item.get("escalated", "No")),
            escalation_details=str(item.get("escalation_details", "")),
            assigned_support_person=str(item.get("assigned_support_person", "")),
            human_review_completed=str(item.get("human_review_completed", "No")),
            workflow_completed=bool(item.get("workflow_completed", True)),
            requested_status=str(item.get("case_status", "Pending")),
        )
        item["case_status"] = validation["case_status"]
    return items


def load_audit_logs(data_dir: Path) -> list[dict[str, Any]]:
    """Return all recorded audit events."""
    return _read_json_list(data_dir / "audit_logs.json")


def audit_logs_dataframe(data_dir: Path) -> pd.DataFrame:
    """Return audit logs as a clean Pandas DataFrame with consistent column names."""
    columns = ["Timestamp", "Scenario ID", "Agent Name", "Action Performed", "Execution Status", "Mode"]
    events = load_audit_logs(data_dir)
    if not events:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            "Timestamp": e.get("timestamp", ""),
            "Scenario ID": e.get("scenario_id", ""),
            "Agent Name": e.get("agent_name", ""),
            "Action Performed": e.get("action", ""),
            "Execution Status": e.get("execution_status", ""),
            "Mode": e.get("mode", ""),
        }
        for e in events
    ]
    return pd.DataFrame(rows, columns=columns)
