from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag.embeddings import EmbeddingModel
from app.rag.index import load_artifacts, tokenize_for_bm25
from app.rag.retriever import HybridRetriever


def test_bm25_preserves_codes_and_currency():
    toks = tokenize_for_bm25("Error U69 PAY-ERR-403 ₹1,00,000 3.49% T+2")
    assert "u69" in toks
    assert "pay-err-403" in toks
    assert "100000" in toks
    assert "3.49%" in toks
    assert "t+2" in toks


def test_retriever_category_coverage_and_abstention():
    settings = get_settings()
    bundle = load_artifacts(settings.resolve_artifact_dir())
    embedder = EmbeddingModel(settings.embedding_model)
    ret = HybridRetriever(bundle, embedder, final_k=6)

    cases = [
        ("What is the senior citizen interest rate on a 1-year FD?", "sample_1.pdf", "answered"),
        ("What does UPI response code U69 mean?", "sample_2.pdf", "answered"),
        ("What is the FinBase Luxe Credit Card annual fee?", "sample_3.pdf", "answered"),
        ("What is the savings account interest rate for ₹5,00,000?", "sample_4.pdf", "answered"),
        ("What is the personal loan foreclosure charge before 24 months?", "sample_5.pdf", "answered"),
        ("What documents are required for Video KYC?", "sample_6.pdf", "answered"),
    ]
    for q, exp_file, exp_gate in cases:
        res = ret.retrieve(q, mode="hybrid")
        assert res.gate_decision == exp_gate
        assert any(c.chunk.source_file == exp_file for c in res.selected), f"{q} missed {exp_file}"

    # Ambiguous & out-of-scope
    assert ret.retrieve("What is the interest rate?").gate_decision == "clarification"
    assert ret.retrieve("What are the charges for international SWIFT wire transfers?").gate_decision == "not_found"

    # Reranker populates bounded relevance_score and rerank_score
    reranked = ret.retrieve("What does UPI response code U69 mean?", mode="hybrid", use_reranker=True)
    assert reranked.selected
    assert all(0.0 <= c.relevance_score <= 1.0 for c in reranked.selected)
    assert all(c.rerank_score > 0.0 for c in reranked.selected)
