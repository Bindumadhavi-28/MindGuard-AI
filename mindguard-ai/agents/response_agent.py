"""Agent 4: Response Agent — drafts structured operational summary from retrieved SOPs."""

from __future__ import annotations

from typing import Any

from services.llm_service import generate_operational_summary


def run_response_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    retrieval_data: dict[str, Any],
    mock_mode: bool = True,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Generate operational summary distinguishing source-backed facts from generated suggestions."""
    retrieved_docs = [
        {
            "doc_id": ref["doc_id"],
            "title": ref["title"],
            "section_reference": ref["section_reference"],
            "text": ref["retrieved_text"],
        }
        for ref in retrieval_data.get("retrieved_sections", [])
    ]

    llm_output = generate_operational_summary(
        scenario_description=intake_data.get("normalized_description", ""),
        category=intake_data.get("category", ""),
        triage_result=triage_data,
        retrieved_docs=retrieved_docs,
        mock_mode=mock_mode,
        model_name=model_name,
    )

    return {
        "mode_label": llm_output["mode_label"],
        "model_used": llm_output["model_used"],
        "operational_summary": llm_output["operational_summary"],
        "source_supported_information": llm_output["source_supported_information"],
        "generated_suggestions": llm_output["generated_suggestions"],
        "status": "Completed",
    }
