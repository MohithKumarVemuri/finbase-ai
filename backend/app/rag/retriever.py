from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from app.rag.chunker import DocumentChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.index import IndexBundle, tokenize_for_bm25

CATEGORY_HINTS: dict[str, tuple[str, ...]] = {
    "fixed_deposits_wealth": ("fixed deposit", "fd ", "fd?", "senior citizen", "mutual fund", "sip", "digital gold", "15g", "15h", "cryptocurrency", "bitcoin", "agricultural"),
    "payments_upi": ("upi", "auto-reversal", "reversal", "u69", "u16", "u30", "u88", "npci", "chargeback", "provisional credit", "pin reset"),
    "credit_cards": ("credit card", "neo", "luxe", "metal card", "mad", "minimum amount due", "lounge", "foreign currency markup", "forex markup", "cash advance"),
    "savings_banking": ("savings account", "mab", "minimum average balance", "imps", "neft", "rtgs", "atm withdrawal", "virtual debit", "physical debit"),
    "personal_loans": ("personal loan", "foreclosure", "part-prepayment", "prepayment", "cibil", "experian", "foir", "emi", "noc", "npa", "loan slab", "pl-micro", "pl-core", "pl-prime", "pl-executive"),
    "kyc_security": ("kyc", "video kyc", "v-kyc", "ovd", "aadhaar", "pan card", "dormant", "inactive", "zero liability", "2fa", "two-factor", "fraud helpline"),
}

AMBIGUOUS_PATTERNS = (
    re.compile(
        r"^\s*(?:what\s+(?:is|are)\s+the\s+|tell\s+me\s+the\s+)?"
        r"(?:interest\s+rate|interest\s+rates|rate\s+of\s+interest|fee|fees|charges|limit|limits|penalty|penalties|minimum\s+amount)\s*\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*(?:how\s+much|what\s+are\s+the\s+charges)\s*\??\s*$", re.I),
)

UNSUPPORTED_TOPIC_PATTERNS = (
    re.compile(r"\b(?:used\s+car\s+loan|car\s+loan|auto\s+loan|home\s+loan|mortgage|education\s+loan|bike\s+loan|two-wheeler\s+loan)\b", re.I),
    re.compile(r"\b(?:chief\s+executive\s+officer|ceo|founder|share\s+price|stock\s+price|swift\s+wire|wire\s+transfer)\b", re.I),
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "for", "with", "at", "by", "from", "as", "or", "and", "if", "what",
    "which", "who", "when", "where", "how", "why", "can", "do", "does", "i", "my",
    "me", "we", "you", "your", "it", "this", "that", "there", "about", "finbase",
}


@dataclass
class RetrievedCandidate:
    chunk: DocumentChunk
    dense_score: float = 0.0
    dense_rank: int | None = None
    bm25_score: float = 0.0
    bm25_rank: int | None = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    relevance_score: float = 0.0


@dataclass
class RetrievalResult:
    query: str
    mode: Literal["dense", "bm25", "hybrid"]
    candidates: list[RetrievedCandidate]
    selected: list[RetrievedCandidate]
    max_dense_score: float
    max_bm25_score: float
    lexical_overlap_ratio: float
    gate_decision: Literal["answered", "not_found", "clarification"]
    gate_reason: str
    latency_ms: float
    category_hint: str | None = None
    debug_ranks: list[dict] = field(default_factory=list)


def detect_category_hint(query: str) -> str | None:
    q = f" {query.lower()} "
    matched = [cat for cat, kws in CATEGORY_HINTS.items() if any(kw in q for kw in kws)]
    return matched[0] if len(matched) == 1 else None


def is_ambiguous_query(query: str) -> bool:
    return any(p.match(query) for p in AMBIGUOUS_PATTERNS)


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_for_bm25(text) if t not in STOPWORDS and len(t) >= 2}


def rerank_candidates(
    query: str,
    candidates: list[RetrievedCandidate],
    cat_hint: str | None = None,
    pool_size: int = 24,
) -> list[RetrievedCandidate]:
    """
    Lightweight cross-feature reranker over the top RRF candidate pool.
    Combines dense cosine similarity, lexical coverage, policy-code/heading match,
    and primary-policy preference into a bounded [0, 1] relevance_score.
    """
    if not candidates:
        return candidates

    q_ctoks = _content_tokens(query)
    q_lower = query.lower()
    head = candidates[:pool_size]
    tail = candidates[pool_size:]

    max_rrf = max((c.rrf_score for c in head), default=1.0) or 1.0

    for cand in head:
        c_ctoks = _content_tokens(cand.chunk.text)
        coverage = (len(q_ctoks & c_ctoks) / len(q_ctoks)) if q_ctoks else 0.0

        heading_text = f"{cand.chunk.heading or ''} {cand.chunk.section or ''}".lower()
        h_ctoks = _content_tokens(heading_text)
        heading_cov = (len(q_ctoks & h_ctoks) / len(q_ctoks)) if (q_ctoks and h_ctoks) else 0.0

        code_bonus = 0.0
        for code in cand.chunk.policy_codes:
            if code.lower() in q_lower:
                code_bonus = 0.15
                break

        dense_norm = max(0.0, min(1.0, cand.dense_score))
        rrf_norm = max(0.0, min(1.0, cand.rrf_score / max_rrf))
        primary_bonus = 0.06 if cand.chunk.content_type in ("policy", "table") else 0.0
        cat_bonus = 0.04 if (cat_hint and cand.chunk.category == cat_hint) else 0.0

        score = (
            0.45 * dense_norm
            + 0.25 * coverage
            + 0.15 * rrf_norm
            + 0.05 * heading_cov
            + code_bonus
            + primary_bonus
            + cat_bonus
        )
        cand.rerank_score = round(score, 6)
        cand.relevance_score = round(max(0.0, min(1.0, score)), 3)

    head_sorted = sorted(
        head,
        key=lambda c: (-c.rerank_score, -c.rrf_score, -c.dense_score, c.chunk.chunk_id),
    )
    return head_sorted + tail


class HybridRetriever:
    """Dense (FAISS), Lexical (BM25), and Hybrid (RRF) retriever with grouping & evidence gate."""

    def __init__(
        self,
        bundle: IndexBundle,
        embedder: EmbeddingModel,
        dense_k: int = 20,
        bm25_k: int = 20,
        final_k: int = 6,
        rrf_k: int = 60,
        min_dense_score: float = 0.35,
        min_hybrid_dense_floor: float = 0.28,
    ) -> None:
        self.bundle = bundle
        self.embedder = embedder
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.final_k = final_k
        self.rrf_k = rrf_k
        self.min_dense_score = min_dense_score
        self.min_hybrid_dense_floor = min_hybrid_dense_floor

    def retrieve(
        self,
        query: str,
        mode: Literal["dense", "bm25", "hybrid"] = "hybrid",
        top_k: int | None = None,
        use_grouping: bool = True,
        use_category_hint: bool = True,
        use_reranker: bool = True,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        k_final = top_k or self.final_k
        n_chunks = len(self.bundle.chunks)

        if is_ambiguous_query(query):
            return RetrievalResult(
                query=query,
                mode=mode,
                candidates=[],
                selected=[],
                max_dense_score=0.0,
                max_bm25_score=0.0,
                lexical_overlap_ratio=0.0,
                gate_decision="clarification",
                gate_reason="Query is ambiguous without product context.",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        cat_hint = detect_category_hint(query) if use_category_hint else None
        cand_map: dict[str, RetrievedCandidate] = {}

        # 1. Dense search (always compute for evidence gate even if mode == 'bm25' unless pure bm25 eval)
        q_vec = self.embedder.encode_query(query)
        k_d = min(self.dense_k, n_chunks)
        d_scores, d_indices = self.bundle.faiss_index.search(q_vec, k_d)
        max_dense = float(d_scores[0][0]) if d_scores.size > 0 else 0.0

        if mode in ("dense", "hybrid"):
            for rank_0, (idx, score) in enumerate(zip(d_indices[0], d_scores[0])):
                if idx < 0:
                    continue
                chunk = self.bundle.chunks[int(idx)]
                cand = cand_map.get(chunk.chunk_id)
                if cand is None:
                    cand = RetrievedCandidate(chunk=chunk)
                    cand_map[chunk.chunk_id] = cand
                cand.dense_score = float(score)
                cand.dense_rank = rank_0 + 1

        # 2. BM25 lexical search
        q_tokens = tokenize_for_bm25(query)
        bm25_scores_arr = (
            self.bundle.bm25.get_scores(q_tokens) if q_tokens else np.zeros(n_chunks, dtype=np.float64)
        )
        max_bm25 = float(np.max(bm25_scores_arr)) if bm25_scores_arr.size > 0 else 0.0

        if mode in ("bm25", "hybrid") and q_tokens:
            # Deterministic argsort descending by score, tie-break by chunk_id ascending
            top_bm25_idx = sorted(
                (i for i, s in enumerate(bm25_scores_arr) if s > 0.0),
                key=lambda i: (-float(bm25_scores_arr[i]), self.bundle.chunks[i].chunk_id),
            )[: self.bm25_k]
            for rank_0, idx in enumerate(top_bm25_idx):
                chunk = self.bundle.chunks[idx]
                cand = cand_map.get(chunk.chunk_id)
                if cand is None:
                    cand = RetrievedCandidate(chunk=chunk)
                    cand_map[chunk.chunk_id] = cand
                cand.bm25_score = float(bm25_scores_arr[idx])
                cand.bm25_rank = rank_0 + 1

        # 3. Compute RRF / ranking score
        for cand in cand_map.values():
            if mode == "dense":
                cand.rrf_score = cand.dense_score
            elif mode == "bm25":
                cand.rrf_score = cand.bm25_score
            else:
                rrf = 0.0
                if cand.dense_rank is not None:
                    rrf += 1.0 / (self.rrf_k + cand.dense_rank)
                if cand.bm25_rank is not None:
                    rrf += 1.0 / (self.rrf_k + cand.bm25_rank)
                # Strong preference for primary policy/table over repeated FAQ templates
                if cand.chunk.content_type in ("policy", "table"):
                    rrf += 0.015
                if cat_hint and cand.chunk.category == cat_hint:
                    rrf += 0.004
                cand.rrf_score = rrf

        ranked = sorted(
            cand_map.values(),
            key=lambda c: (-c.rrf_score, -c.dense_score, -c.bm25_score, c.chunk.chunk_id),
        )
        if use_reranker and mode != "bm25":
            ranked = rerank_candidates(query, ranked, cat_hint=cat_hint)
        else:
            max_s = max((c.rrf_score for c in ranked), default=1.0) or 1.0
            for c in ranked:
                c.relevance_score = round(
                    max(0.0, min(1.0, c.dense_score if mode == "dense" else c.rrf_score / max_s)),
                    3,
                )

        # 4. Group repeated FAQ equivalents & select diverse top-K
        selected: list[RetrievedCandidate] = []
        seen_groups: set[str] = set()
        for cand in ranked:
            grp = cand.chunk.evidence_group
            if use_grouping and grp in seen_groups:
                continue
            seen_groups.add(grp)
            selected.append(cand)
            if len(selected) >= k_final:
                break

        # 4b. Evidence-link expansion: if top results are FAQs, ensure primary policy/table
        # chunks from the same document with high keyword/dense relevance are included.
        if use_grouping and selected and mode != "bm25":
            has_primary = any(c.chunk.content_type in ("policy", "table") for c in selected[:3])
            if not has_primary:
                primary_doc = selected[0].chunk.source_file
                extra_primaries = [
                    c for c in ranked
                    if c.chunk.source_file == primary_doc
                    and c.chunk.content_type in ("policy", "table")
                    and c.chunk.evidence_group not in seen_groups
                ][:2]
                if extra_primaries:
                    for ep in extra_primaries:
                        seen_groups.add(ep.chunk.evidence_group)
                    selected = (extra_primaries + selected)[:k_final]

        # 5. Compute lexical overlap ratio on selected chunks for evidence gate
        q_ctoks = _content_tokens(query)
        max_overlap = 0.0
        if q_ctoks and selected:
            for cand in selected:
                c_ctoks = _content_tokens(cand.chunk.text)
                overlap = len(q_ctoks & c_ctoks) / len(q_ctoks)
                max_overlap = max(max_overlap, overlap)

        # 6. Evidence gate
        gate_decision: Literal["answered", "not_found", "clarification"] = "answered"
        gate_reason = "Sufficient policy evidence retrieved."
        if not selected:
            gate_decision = "not_found"
            gate_reason = "No matching chunks retrieved."
        elif mode == "bm25":
            if max_bm25 <= 0.0 or max_overlap < 0.25:
                gate_decision = "not_found"
                gate_reason = f"Insufficient lexical match (max_bm25={max_bm25:.2f}, overlap={max_overlap:.2f})."
        else:
            # Reject explicit out-of-scope products/entities not present in selected evidence
            for pat in UNSUPPORTED_TOPIC_PATTERNS:
                m = pat.search(query)
                if m:
                    term = m.group(0).lower()
                    if not any(term in c.chunk.text.lower() for c in selected):
                        gate_decision = "not_found"
                        gate_reason = f"Unsupported topic '{m.group(0)}' not found in policy evidence."
                        break

            top_dense = max(max_dense, max((c.dense_score for c in selected), default=0.0))
            if gate_decision != "not_found" and top_dense < self.min_hybrid_dense_floor:
                gate_decision = "not_found"
                gate_reason = f"Dense similarity {top_dense:.3f} below floor {self.min_hybrid_dense_floor}."
            elif gate_decision != "not_found" and top_dense < 0.50 and max_overlap < 0.50:
                gate_decision = "not_found"
                gate_reason = (
                    f"Dense similarity {top_dense:.3f} < 0.50 "
                    f"and lexical overlap {max_overlap:.2f} < 0.50."
                )
            elif gate_decision != "not_found" and top_dense < 0.62 and max_overlap < 0.45:
                gate_decision = "not_found"
                gate_reason = (
                    f"Dense similarity {top_dense:.3f} < 0.62 "
                    f"and lexical overlap {max_overlap:.2f} < 0.45."
                )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        debug_ranks = [
            {
                "chunk_id": c.chunk.chunk_id,
                "source_file": c.chunk.source_file,
                "page_start": c.chunk.page_start,
                "section": c.chunk.subsection or c.chunk.section,
                "content_type": c.chunk.content_type,
                "dense_rank": c.dense_rank,
                "dense_score": round(c.dense_score, 4),
                "bm25_rank": c.bm25_rank,
                "bm25_score": round(c.bm25_score, 4),
                "rrf_score": round(c.rrf_score, 6),
                "rerank_score": round(c.rerank_score, 6),
                "relevance_score": c.relevance_score,
            }
            for c in selected
        ]

        return RetrievalResult(
            query=query,
            mode=mode,
            candidates=ranked,
            selected=selected,
            max_dense_score=max_dense,
            max_bm25_score=max_bm25,
            lexical_overlap_ratio=max_overlap,
            gate_decision=gate_decision,
            gate_reason=gate_reason,
            latency_ms=latency_ms,
            category_hint=cat_hint,
            debug_ranks=debug_ranks,
        )
