"""LLM and Deterministic Mock generation service (Mock Mode enabled by default)."""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()


class LLMServiceError(RuntimeError):
    """Raised when live Groq LLM execution fails or is misconfigured."""


def resolve_groq_api_key() -> str:
    """Safely read GROQ_API_KEY from environment or Streamlit secrets without exposing it."""
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st  # Local import so unit tests run without Streamlit server

        if "GROQ_API_KEY" in st.secrets:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        pass
    return ""


def generate_operational_summary(
    *,
    scenario_description: str,
    category: str,
    triage_result: dict[str, Any],
    retrieved_docs: list[dict[str, Any]],
    mock_mode: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Produce source-grounded operational summary + clearly separated generated suggestions.

    In Mock Mode (default), works deterministically offline with zero API keys and labels
    generated content as simulated.
    """
    source_supported_points = [
        f"[{doc.get('doc_id')}] {doc.get('title')} ({doc.get('section_reference')}): {doc.get('text', '')[:240]}"
        for doc in retrieved_docs
    ]

    if mock_mode:
        if triage_result.get("imminent_danger"):
            operational_summary = (
                "[SIMULATED - MOCK MODE] Explicit safety-critical indicators were detected in this fictional scenario. "
                "This prototype cannot manage real emergencies or determine safety. Follow the retrieved SOP sections "
                "to involve a qualified human responder immediately and execute the organization's emergency escalation procedure."
            )
            generated_suggestions = [
                "[SIMULATED] Maintain calm, continuous human presence and never leave an acutely distressed person isolated.",
                "[SIMULATED] Immediately notify the designated qualified campus responder / emergency coordinator per SOP.",
                "[SIMULATED] Do not offer clinical diagnoses or therapy; hand over directly to qualified clinical or emergency services.",
                "[SIMULATED] Record only non-clinical operational timestamps in the audit log and route for mandatory human review.",
            ]
        elif triage_result.get("human_review_required"):
            operational_summary = (
                "[SIMULATED - MOCK MODE] The scenario describes distress or safety-relevant concerns requiring qualified human review. "
                "Retrieved SOP guidance emphasizes empathetic non-judgmental listening, avoiding clinical assumptions, "
                "and connecting the individual with qualified campus or helpline support."
            )
            generated_suggestions = [
                "[SIMULATED] Engage calmly using supportive, non-judgmental listening (WHO PFA Look-Listen-Link).",
                "[SIMULATED] Ask a qualified human counselor or supervisor to review the case rather than relying on automated text analysis.",
                "[SIMULATED] Share verified support options (such as Tele-MANAS 14416 / campus counseling) without making clinical claims.",
                "[SIMULATED] Escalate immediately if any self-harm intent or imminent danger indicator emerges.",
            ]
        else:
            operational_summary = (
                "[SIMULATED - MOCK MODE] No explicit self-harm keywords were matched, but absence of keywords never guarantees "
                "that a person is safe. Route this scenario for conservative human review and follow standard SOP check-in guidance."
            )
            generated_suggestions = [
                "[SIMULATED] Conduct a supportive human check-in rather than assuming the scenario is low risk.",
                "[SIMULATED] Share accessible wellness and counseling resources transparently.",
                "[SIMULATED] Escalate immediately if warning signs or distress escalate during human conversation.",
            ]

        return {
            "mode_label": "Mock Mode (Simulated)",
            "model_used": "deterministic-mock-v1",
            "source_supported_information": source_supported_points,
            "generated_suggestions": generated_suggestions,
            "operational_summary": operational_summary,
        }

    # Live Groq LLM Mode
    api_key = resolve_groq_api_key()
    if not api_key:
        raise LLMServiceError(
            "GROQ_API_KEY is not configured in environment variables or Streamlit secrets. "
            "Add GROQ_API_KEY to .env or switch back to Mock Mode."
        )

    chosen_model = model_name or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    context_block = "\n".join(
        f"- [{d.get('doc_id')}] {d.get('title')} ({d.get('section_reference')}): {d.get('text', '')}"
        for d in retrieved_docs
    ) or "No matching SOP documents retrieved."

    system_prompt = (
        "You are an operational SOP assistant for MindGuard AI (decision-support prototype only). "
        "STRICT RULES:\n"
        "1. NEVER diagnose a person, provide medical/clinical treatment instructions, or assign a clinical risk score.\n"
        "2. NEVER state that a person is 'safe' or 'low risk'. Always recommend qualified human review.\n"
        "3. Use ONLY the provided Retrieved SOP Passages for policy claims. Do NOT invent laws, URLs, or citations.\n"
        "4. Return strict JSON with keys: `operational_summary` (string) and `generated_suggestions` (array of 3-4 concise strings)."
    )
    user_prompt = (
        f"Category: {category}\n"
        f"Fictional Scenario: {scenario_description}\n"
        f"Safety Triage Output: {json.dumps(triage_result)}\n\n"
        f"Retrieved SOP Passages:\n{context_block}"
    )

    try:
        client = Groq(api_key=api_key, timeout=25.0)
        completion = client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        raw_content = completion.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
        summary = str(parsed.get("operational_summary") or "").strip()
        suggestions = [str(s) for s in (parsed.get("generated_suggestions") or []) if str(s).strip()]
        if not summary or not suggestions:
            raise LLMServiceError("LLM returned incomplete JSON fields.")
    except Exception as exc:
        raise LLMServiceError(
            f"Groq LLM request failed ({exc}). You can switch back to Mock Mode in the sidebar."
        ) from exc

    return {
        "mode_label": f"LLM Mode (Groq: {chosen_model})",
        "model_used": chosen_model,
        "source_supported_information": source_supported_points,
        "generated_suggestions": suggestions,
        "operational_summary": summary,
    }
