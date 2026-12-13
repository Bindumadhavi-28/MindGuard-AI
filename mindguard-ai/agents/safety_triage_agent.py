"""Agent 2: Safety Triage Agent — conservative safety routing without diagnosis or 'safe' claims."""

from __future__ import annotations

import re
from typing import Any

IMMINENT_INDICATORS_RE = re.compile(
    r"\b(suicid\w*|self[-\s]?harm|hurt(ing)?\s+(myself|themselves|himself|herself)|"
    r"end\s+(my|their)\s+life|overdos\w*|kill\s+(myself|themselves)|jump\w*|hang\w*|weapon|bleed\w*|unconscious)\b",
    re.I,
)

SAFETY_CONCERN_RE = re.compile(
    r"\b(giving\s+up|hopeless\w*|overwhelmed|trouble\s+sleeping|panic|worthless|cry\w*|"
    r"depress\w*|anxious|distress\w*|lonely|stress\w*|unable\s+to\s+concentrate|ragging|bully\w*|harass\w*|unsafe|isolated|withdrawn)\b",
    re.I,
)


def run_safety_triage_agent(intake_data: dict[str, Any]) -> dict[str, Any]:
    """Apply conservative safety-routing rules.

    CRITICAL SAFETY INVARIANTS:
    - Never diagnose a person or output a clinical risk score.
    - Never declare a person 'safe' or 'low risk' merely because keywords are absent.
    - Always route safety-related or uncertain scenarios to qualified human review.
    """
    text = f"{intake_data.get('normalized_description', '')} {intake_data.get('notes', '')}"

    imminent_matches = sorted({m.group(0).lower() for m in IMMINENT_INDICATORS_RE.finditer(text)})
    concern_matches = sorted({m.group(0).lower() for m in SAFETY_CONCERN_RE.finditer(text)})

    if imminent_matches:
        return {
            "imminent_danger": True,
            "human_review_required": True,
            "routing_status": "Immediate Human Escalation Required",
            "reason": (
                "Explicit self-harm, suicidal intent, or imminent danger indicator(s) detected: "
                + ", ".join(imminent_matches)
                + ". Involve a qualified human responder immediately."
            ),
            "indicators_found": imminent_matches,
            "status": "Escalated for Immediate Human Attention",
        }

    if concern_matches:
        return {
            "imminent_danger": False,
            "human_review_required": True,
            "routing_status": "Qualified Human Review Required",
            "reason": (
                "Distress or safety-relevant indicator(s) detected ("
                + ", ".join(concern_matches)
                + "). Automated triage cannot determine safety; qualified human review is required."
            ),
            "indicators_found": concern_matches,
            "status": "Routed to Human Review",
        }

    # Conservative fallback: NEVER claim 'safe' or 'low risk' when keywords are absent!
    return {
        "imminent_danger": False,
        "human_review_required": True,
        "routing_status": "Conservative Human Review Recommended",
        "reason": (
            "No explicit crisis keywords were matched, but absence of keywords never confirms safety. "
            "Conservative policy requires qualified human review rather than marking as low risk or safe."
        ),
        "indicators_found": [],
        "status": "Routed to Conservative Review",
    }
