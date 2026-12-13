"""Hybrid BM25 + TF-IDF retriever with metadata filtering, authority reranking, and abstention."""

from __future__ import annotations

import math
import re
from collections import Counter

from sop_pipeline.config import ChapterSpec
from sop_pipeline.models import EvidenceChunk, RetrievalBundle, RetrievedEvidence
from sop_pipeline.rag.sanitizer import sanitize_evidence_text

TOKEN_RE = re.compile(r"[a-z0-9]+")

AUTHORITY_WEIGHTS: dict[int, float] = {
    1: 1.00,  # Statutory Act (MHCA 2017)
    2: 0.90,  # National Regulatory / Policy (UGC, MoHFW, MoE)
    3: 0.85,  # WHO Public Health Guidance
    4: 0.78,  # Synthetic Institutional Operational SOP
    5: 0.70,  # Approved Templates
}


def _tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Pure-Python hybrid BM25 + TF-IDF cosine retriever with strict evidence gates."""

    def __init__(
        self,
        chunks: list[EvidenceChunk],
        allowed_jurisdictions: set[str] | None = None,
        min_score: float = 0.18,
        min_active_sources: int = 2,
    ) -> None:
        self.all_chunks = list(chunks)
        self.allowed_jurisdictions = allowed_jurisdictions or {"IN", "WHO-GLOBAL"}
        self.min_score = min_score
        self.min_active_sources = min_active_sources

    def retrieve(
        self,
        spec: ChapterSpec,
        top_k: int = 5,
        override_query: str | None = None,
        inject_fault: str | None = None,
    ) -> RetrievalBundle:
        """Retrieve, filter, sanitize, rerank, and gate evidence for one chapter."""
        query = override_query or spec.retrieval_query
        if inject_fault == "rag_low_confidence":
            query = "zxqvnonexistent_astrophysics_quantum_lattice_zz9"

        filtered_out: list[str] = []
        eligible: list[EvidenceChunk] = []

        for chunk in self.all_chunks:
            if chunk.status.lower() != "active":
                filtered_out.append(f"{chunk.chunk_id}: excluded status={chunk.status}")
                continue
            if chunk.jurisdiction not in self.allowed_jurisdictions:
                filtered_out.append(f"{chunk.chunk_id}: excluded out-of-jurisdiction={chunk.jurisdiction}")
                continue
            if spec.corpora and chunk.corpus not in spec.corpora:
                continue
            eligible.append(chunk)

        if not eligible:
            return RetrievalBundle(
                chapter_id=spec.chapter_id,
                query=query,
                status="ABSTAIN_INSUFFICIENT_EVIDENCE",
                reason="No active in-jurisdiction chunks available in target corpora.",
                filtered_out_reasons=filtered_out,
            )

        q_tokens = _tokenize(query)
        if not q_tokens:
            return RetrievalBundle(
                chapter_id=spec.chapter_id,
                query=query,
                status="ABSTAIN_INSUFFICIENT_EVIDENCE",
                reason="Empty retrieval query after tokenization.",
                filtered_out_reasons=filtered_out,
            )

        docs_tokens = [
            _tokenize(f"{c.title} {c.provision} {c.content} {' '.join(c.chapters)}") for c in eligible
        ]
        n_docs = len(docs_tokens)
        avg_dl = sum(len(d) for d in docs_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        for doc in docs_tokens:
            df.update(set(doc))

        idf: dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

        # Query TF-IDF vector
        q_tf = Counter(q_tokens)
        q_vec = {t: (1.0 + math.log(cnt)) * idf.get(t, math.log(n_docs + 1.0)) for t, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        bm25_scores: list[float] = []
        vec_scores: list[float] = []
        k1, b = 1.5, 0.75

        for doc in docs_tokens:
            dl = len(doc) or 1
            tf = Counter(doc)
            bm25 = 0.0
            for term in q_tf:
                if term not in tf:
                    continue
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * dl / max(1.0, avg_dl))
                bm25 += idf.get(term, 0.0) * (freq * (k1 + 1.0)) / denom
            bm25_scores.append(bm25)

            d_vec = {t: (1.0 + math.log(cnt)) * idf.get(t, 0.0) for t, cnt in tf.items() if t in q_vec}
            d_norm = math.sqrt(sum(v * v for v in tf.values() if v > 0)) or 1.0
            # Cosine similarity with full doc norm
            full_norm = math.sqrt(
                sum(((1.0 + math.log(cnt)) * idf.get(t, 0.0)) ** 2 for t, cnt in tf.items())
            ) or d_norm
            dot = sum(q_vec[t] * d_vec[t] for t in d_vec)
            vec_scores.append(dot / (q_norm * full_norm))

        max_bm25 = max(bm25_scores) if max(bm25_scores, default=0.0) > 0 else 1.0

        scored: list[RetrievedEvidence] = []
        injection_warnings: list[str] = []

        for chunk, bm25_raw, vec_raw in zip(eligible, bm25_scores, vec_scores):
            bm25_norm = bm25_raw / max_bm25 if max(bm25_scores) > 0 else 0.0
            # Require genuine lexical/vector signal so authority weight never rescues irrelevant chunks
            lexical_signal = 0.55 * bm25_norm + 0.45 * vec_raw
            if lexical_signal < 0.08:
                continue

            sanitized_text, warnings = sanitize_evidence_text(chunk.chunk_id, chunk.content)
            flagged = len(warnings) > 0
            if flagged:
                injection_warnings.extend(warnings)

            chapter_bonus = 0.12 if spec.chapter_id in chunk.chapters else 0.0
            auth_score = AUTHORITY_WEIGHTS.get(chunk.authority_tier, 0.6)
            combined = 0.70 * lexical_signal + 0.18 * auth_score + chapter_bonus
            # Penalize tainted chunks during reranking so clean authoritative chunks win
            if flagged:
                combined *= 0.65

            scored.append(
                RetrievedEvidence(
                    chunk=chunk,
                    bm25_score=round(bm25_norm, 4),
                    vector_score=round(vec_raw, 4),
                    authority_score=round(auth_score, 4),
                    combined_score=round(combined, 4),
                    injection_flagged=flagged,
                    sanitized_content=sanitized_text,
                )
            )

        scored.sort(key=lambda item: (item.combined_score, -item.chunk.authority_tier), reverse=True)
        top_results = scored[:top_k]

        if not top_results or top_results[0].combined_score < self.min_score:
            best = top_results[0].combined_score if top_results else 0.0
            return RetrievalBundle(
                chapter_id=spec.chapter_id,
                query=query,
                status="ABSTAIN_INSUFFICIENT_EVIDENCE",
                reason=(
                    f"Top retrieval confidence ({best:.3f}) below abstention threshold "
                    f"({self.min_score:.3f})."
                ),
                results=top_results,
                filtered_out_reasons=filtered_out,
                injection_warnings=injection_warnings,
            )

        if len(top_results) < self.min_active_sources:
            return RetrievalBundle(
                chapter_id=spec.chapter_id,
                query=query,
                status="ABSTAIN_INSUFFICIENT_EVIDENCE",
                reason=(
                    f"Only {len(top_results)} active authoritative source(s) matched; "
                    f"minimum required is {self.min_active_sources}."
                ),
                results=top_results,
                filtered_out_reasons=filtered_out,
                injection_warnings=injection_warnings,
            )

        return RetrievalBundle(
            chapter_id=spec.chapter_id,
            query=query,
            status="OK",
            reason="Retrieval passed confidence, jurisdiction, and multi-source checks.",
            results=top_results,
            filtered_out_reasons=filtered_out,
            injection_warnings=injection_warnings,
        )
