"""TF-IDF + keyword SOP retrieval service with TXT/PDF upload support."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

WORD_RE = re.compile(r"[a-z0-9]+")
TFIDF_WEIGHT = 0.75
KEYWORD_WEIGHT = 0.25
PASSAGE_MAX_CHARS = 700


def load_sop_documents(kb_path: Path, extra_docs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Load sample SOP JSON documents and merge any session-uploaded documents."""
    docs: list[dict[str, Any]] = []
    if kb_path.exists():
        docs.extend(json.loads(kb_path.read_text(encoding="utf-8")))
    if extra_docs:
        docs.extend(extra_docs)
    return docs


def parse_uploaded_document(filename: str, raw_bytes: bytes) -> dict[str, Any]:
    """Extract text from an uploaded TXT or PDF file with clear unverified metadata."""
    lower = filename.lower()
    if lower.endswith(".txt"):
        text = raw_bytes.decode("utf-8", errors="replace").strip()
    elif lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages).strip()
    else:
        raise ValueError("Unsupported file type. Please upload a .txt or .pdf file.")

    if not text:
        raise ValueError(f"Uploaded file '{filename}' contained no readable text.")

    safe_id = "UPLOAD-" + re.sub(r"[^A-Za-z0-9_-]", "-", Path(filename).stem)[:24]
    return {
        "doc_id": safe_id,
        "title": f"Uploaded Document: {filename}",
        "issuing_organization": "Operator Uploaded (Unverified Source)",
        "publication_date": "Unavailable / Unverified",
        "section_reference": "Full Uploaded Extract (Page/Section Unverified)",
        "url": "Unavailable / Local Upload",
        "verification_status": "Unverified Uploaded Document",
        "category": "Uploaded Reference",
        "text": text[:4000],
    }


def search_sop_documents(
    query: str,
    documents: list[dict[str, Any]],
    top_k: int = 3,
    min_score: float = 0.05,
    algorithm: str = "combined",
) -> list[dict[str, Any]]:
    """Rank source passages and retain their originating document and authority metadata."""
    cleaned_query = query.strip()
    if not cleaned_query or not documents:
        return []
    if algorithm not in {"keyword", "tfidf", "combined"}:
        raise ValueError("algorithm must be 'keyword', 'tfidf', or 'combined'.")

    passages: list[dict[str, Any]] = []
    for document in documents:
        source_text = str(document.get("text", "")).strip()
        if not source_text:
            continue
        chunks = [
            " ".join(part.split())
            for part in re.split(r"(?<=[.!?])\s+|\n+", source_text)
            if part.strip()
        ]
        current: list[str] = []
        current_length = 0
        passage_number = 1
        for chunk in chunks:
            if current and current_length + len(chunk) > PASSAGE_MAX_CHARS:
                passage = dict(document)
                passage.update(
                    {
                        "source_doc_id": document.get("doc_id", "UNKNOWN"),
                        "passage_id": f"{document.get('doc_id', 'UNKNOWN')}#P{passage_number}",
                        "text": " ".join(current),
                    }
                )
                passages.append(passage)
                passage_number += 1
                current = []
                current_length = 0
            current.append(chunk)
            current_length += len(chunk) + 1
        if current:
            passage = dict(document)
            passage.update(
                {
                    "source_doc_id": document.get("doc_id", "UNKNOWN"),
                    "passage_id": f"{document.get('doc_id', 'UNKNOWN')}#P{passage_number}",
                    "text": " ".join(current),
                }
            )
            passages.append(passage)

    if not passages:
        return []

    corpus_texts = [
        f"{d.get('title', '')} {d.get('category', '')} {d.get('section_reference', '')} {d.get('text', '')}"
        for d in passages
    ]
    cos_scores = [0.0] * len(passages)
    if algorithm in {"tfidf", "combined"}:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(corpus_texts)
        query_vec = vectorizer.transform([cleaned_query])
        cos_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    q_words = set(WORD_RE.findall(cleaned_query.lower()))
    ranked: list[dict[str, Any]] = []

    for doc, cos_score in zip(passages, cos_scores):
        doc_words = set(WORD_RE.findall(f"{doc.get('title', '')} {doc.get('text', '')}".lower()))
        kw_overlap = len(q_words & doc_words) / max(1, len(q_words))
        score = (
            kw_overlap
            if algorithm == "keyword"
            else float(cos_score)
            if algorithm == "tfidf"
            else float(TFIDF_WEIGHT * cos_score + KEYWORD_WEIGHT * kw_overlap)
        )
        if score >= min_score:
            entry = dict(doc)
            entry["score"] = round(score, 4)
            status = str(doc.get("verification_status", "")).lower()
            approval_status = str(doc.get("approval_status", "")).lower()
            entry["authority_status"] = (
                "Approved Institutional SOP"
                if approval_status in {"approved", "approved institutional sop"}
                else (
                    "Verified Public Reference"
                    if status.startswith("verified")
                    else "Fictional Demonstration Sample"
                    if "fictional" in status
                    else "Unverified Source"
                )
            )
            entry["is_approved_institutional_sop"] = (
                approval_status in {"approved", "approved institutional sop"}
            )
            ranked.append(entry)

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]
