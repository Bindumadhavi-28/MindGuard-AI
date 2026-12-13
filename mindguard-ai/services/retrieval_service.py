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
) -> list[dict[str, Any]]:
    """Rank SOP documents using scikit-learn TF-IDF cosine similarity + keyword overlap."""
    cleaned_query = query.strip()
    if not cleaned_query or not documents:
        return []

    corpus_texts = [
        f"{d.get('title', '')} {d.get('category', '')} {d.get('section_reference', '')} {d.get('text', '')}"
        for d in documents
    ]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(corpus_texts)
    query_vec = vectorizer.transform([cleaned_query])
    cos_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    q_words = set(WORD_RE.findall(cleaned_query.lower()))
    ranked: list[dict[str, Any]] = []

    for doc, cos_score in zip(documents, cos_scores):
        doc_words = set(WORD_RE.findall(f"{doc.get('title', '')} {doc.get('text', '')}".lower()))
        kw_overlap = len(q_words & doc_words) / max(1, len(q_words))
        combined = float(0.75 * cos_score + 0.25 * kw_overlap)
        if combined >= min_score:
            entry = dict(doc)
            entry["score"] = round(combined, 4)
            ranked.append(entry)

    ranked.sort(key=lambda item: item["score"], reverse=True)
    return ranked[:top_k]
