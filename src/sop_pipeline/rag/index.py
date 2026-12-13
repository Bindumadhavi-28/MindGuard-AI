"""Corpus loader and deterministic hash computation for RAG knowledge bases."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from sop_pipeline.models import EvidenceChunk

CORPUS_FILES: tuple[str, ...] = (
    "legal_regulatory.json",
    "public_health_guidance.json",
    "institutional_operational.json",
    "approved_templates.json",
)


def load_corpora(kb_dir: Path, extra_chunks: list[EvidenceChunk] | None = None) -> tuple[list[EvidenceChunk], str]:
    """Load all verified corpus JSON files and compute a deterministic SHA-256 corpus hash."""
    corpora_dir = kb_dir / "corpora"
    chunks: list[EvidenceChunk] = []
    hasher = hashlib.sha256()

    for filename in CORPUS_FILES:
        fpath = corpora_dir / filename
        if not fpath.exists():
            continue
        raw_bytes = fpath.read_bytes()
        hasher.update(filename.encode("utf-8"))
        hasher.update(raw_bytes)
        items = json.loads(raw_bytes.decode("utf-8"))
        for item in items:
            chunks.append(EvidenceChunk.model_validate(item))

    if extra_chunks:
        for chunk in extra_chunks:
            chunks.append(chunk)
            hasher.update(chunk.model_dump_json().encode("utf-8"))

    return chunks, hasher.hexdigest()
