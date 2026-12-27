from __future__ import annotations

import time
import uuid

from app.config import Settings
from app.rag.embeddings import EmbeddingModel
from app.rag.generator import GeminiGenerator
from app.rag.index import IndexBundle
from app.rag.prompt import SYSTEM_PROMPT, build_user_prompt
from app.rag.retriever import HybridRetriever
from app.rag.validation import redact_pii, validate_and_hydrate
from app.schemas import ChatResponse, HistoryTurn
from app.services.cache import QueryCache
from app.services.conversation import resolve_standalone_query

NOT_FOUND_MESSAGE = "I couldn't find information about that in the supplied FinBase knowledge base."
CLARIFICATION_MESSAGE = (
    "Could you specify which FinBase product you are asking about "
    "(Fixed Deposits/Wealth, UPI/Payments, Credit Cards, Digital Savings Account, Personal Loans, or KYC/Security)?"
)


class FinBasePipeline:
    """End-to-end grounded RAG pipeline: resolve -> retrieve -> gate -> generate -> validate."""

    def __init__(
        self,
        settings: Settings,
        bundle: IndexBundle,
        embedder: EmbeddingModel,
        generator: GeminiGenerator | None = None,
    ) -> None:
        self.settings = settings
        self.bundle = bundle
        self.embedder = embedder
        self.retriever = HybridRetriever(
            bundle=bundle,
            embedder=embedder,
            dense_k=settings.dense_k,
            bm25_k=settings.bm25_k,
            final_k=settings.final_k,
            rrf_k=settings.rrf_k,
            min_dense_score=settings.min_dense_score,
            min_hybrid_dense_floor=settings.min_hybrid_dense_floor,
        )
        self.generator = generator or GeminiGenerator(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            timeout_seconds=settings.request_timeout_seconds,
        )
        self.cache: QueryCache[ChatResponse] = QueryCache(
            max_entries=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )

    def answer(
        self,
        message: str,
        history: list[HistoryTurn] | None = None,
        request_id: str | None = None,
    ) -> ChatResponse:
        t0 = time.perf_counter()
        rid = request_id or uuid.uuid4().hex[:12]

        clean_msg = redact_pii(message.strip())
        bounded_history = [
            HistoryTurn(role=h.role, content=redact_pii(h.content.strip()))
            for h in (history or [])[-(self.settings.max_history_turns * 2) :]
        ]
        standalone = resolve_standalone_query(
            clean_msg,
            bounded_history,
            max_turns=self.settings.max_history_turns,
        )
        cache_key = f"{self.settings.retrieval_mode}:{standalone.strip().lower()}"
        cached_resp = self.cache.get(cache_key)
        if cached_resp is not None:
            return cached_resp.model_copy(
                update={
                    "request_id": rid,
                    "cached": True,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )

        ret = self.retriever.retrieve(
            standalone,
            mode=self.settings.retrieval_mode,
            top_k=self.settings.final_k,
            use_reranker=self.settings.enable_reranker,
        )

        if ret.gate_decision == "clarification":
            resp = ChatResponse(
                status="clarification",
                answer=CLARIFICATION_MESSAGE,
                claims=[],
                sources=[],
                request_id=rid,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                standalone_query=standalone,
                confidence="low",
            )
            self.cache.set(cache_key, resp)
            return resp

        if ret.gate_decision == "not_found":
            resp = ChatResponse(
                status="not_found",
                answer=NOT_FOUND_MESSAGE,
                claims=[],
                sources=[],
                request_id=rid,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                standalone_query=standalone,
                confidence="low",
            )
            self.cache.set(cache_key, resp)
            return resp

        context_map = {c.chunk.chunk_id: c.chunk for c in ret.selected}
        relevance_scores = {c.chunk.chunk_id: c.relevance_score for c in ret.selected}
        user_prompt = build_user_prompt(clean_msg, standalone, ret.selected, bounded_history)
        raw_output = self.generator.generate(SYSTEM_PROMPT, user_prompt)

        status, ans_text, claims, sources, needs_repair = validate_and_hydrate(
            raw_output,
            context_map,
            relevance_scores=relevance_scores,
            query_text=standalone,
        )
        if needs_repair:
            repair_prompt = (
                user_prompt
                + "\n\nCORRECTION: Your previous output cited invalid evidence IDs or unverified numbers. "
                "Cite ONLY exact evidence IDs from EVIDENCE and exact figures from those blocks, or return not_found."
            )
            raw_output = self.generator.generate(SYSTEM_PROMPT, repair_prompt)
            status, ans_text, claims, sources, _ = validate_and_hydrate(
                raw_output,
                context_map,
                relevance_scores=relevance_scores,
                query_text=standalone,
            )

        top_rel = max((s.relevance_score or 0.0 for s in sources), default=ret.max_dense_score)
        if status == "not_found":
            confidence = "low"
        elif status == "answered" and top_rel >= 0.62:
            confidence = "high"
        else:
            confidence = "medium"

        resp = ChatResponse(
            status=status,  # type: ignore[arg-type]
            answer=ans_text,
            claims=claims,
            sources=sources,
            request_id=rid,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            standalone_query=standalone,
            confidence=confidence,  # type: ignore[arg-type]
        )
        self.cache.set(cache_key, resp)
        return resp
