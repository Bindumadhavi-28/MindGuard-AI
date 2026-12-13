"""Agent 3: SOP Retrieval Agent — searches sample SOP knowledge base with exact metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from services.retrieval_service import load_sop_documents, search_sop_documents


def run_sop_retrieval_agent(
    *,
    intake_data: dict[str, Any],
    triage_data: dict[str, Any],
    kb_path: Path,
    extra_docs: list[dict[str, Any]] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Retrieve matching SOP passages and exact source metadata without inventing citations."""
    documents = load_sop_documents(kb_path, extra_docs=extra_docs)
    query = intake_data.get("combined_query", "")
    if triage_data.get("imminent_danger"):
        query = f"emergency escalation immediate safety self-harm {query}"

    matches = search_sop_documents(query=query, documents=documents, top_k=top_k)

    source_references = [
        {
            "doc_id": doc.get("doc_id", "UNKNOWN"),
            "title": doc.get("title", "Untitled Document"),
            "issuing_organization": doc.get("issuing_organization", "Unavailable"),
            "publication_date": doc.get("publication_date", "Unavailable"),
            "section_reference": doc.get("section_reference", "Unavailable"),
            "url": doc.get("url", "Unavailable / Unverified"),
            "verification_status": doc.get("verification_status", "Unverified"),
            "score": doc.get("score", 0.0),
            "retrieved_text": doc.get("text", ""),
        }
        for doc in matches
    ]

    return {
        "total_kb_documents": len(documents),
        "retrieved_count": len(source_references),
        "retrieved_sections": source_references,
        "status": "Completed" if source_references else "Completed (No High-Confidence Match)",
    }
