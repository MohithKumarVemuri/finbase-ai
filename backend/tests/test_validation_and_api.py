from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.main import app
from app.rag.embeddings import EmbeddingModel
from app.rag.generator import GeminiStructuredOutput, GeneratedClaim, ProviderUnavailableError
from app.rag.index import load_artifacts
from app.rag.pipeline import FinBasePipeline
from app.rag.validation import redact_pii, validate_and_hydrate
from app.schemas import HistoryTurn


def test_pii_redaction():
    raw = "My PAN is ABCDE1234F and Aadhaar 1234 5678 9012 and OTP is 456789."
    red = redact_pii(raw)
    assert "ABCDE1234F" not in red
    assert "1234 5678 9012" not in red
    assert "456789" not in red


def test_validation_rejects_invented_citations_and_mismatched_numbers():
    settings = get_settings()
    bundle = load_artifacts(settings.resolve_artifact_dir())
    sample_chunk = next(
        c for c in bundle.chunks if c.source_file == "sample_5.pdf" and c.subsection == "6.2"
    )
    ctx = {sample_chunk.chunk_id: sample_chunk}

    # Invented ID
    bad_out = GeminiStructuredOutput(
        status="answered",
        claims=[GeneratedClaim(text="Foreclosure fee is 3%.", evidence_ids=["fake_id_999"])],
    )
    status, _, claims, sources, needs_repair = validate_and_hydrate(bad_out, ctx)
    assert status == "not_found"
    assert claims == []
    assert sources == []
    assert needs_repair is True

    # Mismatched number (hallucinated 99%)
    bad_num = GeminiStructuredOutput(
        status="answered",
        claims=[GeneratedClaim(text="Foreclosure fee is 99%.", evidence_ids=[sample_chunk.chunk_id])],
    )
    status, _, claims, _, needs_repair = validate_and_hydrate(bad_num, ctx)
    assert status == "not_found"
    assert needs_repair is True

    # Valid grounded claim
    good_out = GeminiStructuredOutput(
        status="answered",
        claims=[
            GeneratedClaim(
                text="The foreclosure charge is 3% of the outstanding principal before 24 months.",
                evidence_ids=[sample_chunk.chunk_id],
            )
        ],
    )
    status, ans, claims, sources, needs_repair = validate_and_hydrate(good_out, ctx)
    assert status == "answered"
    assert "3%" in ans
    assert len(sources) == 1
    assert sources[0].document == "sample_5.pdf"
    assert needs_repair is False


def test_mocked_pipeline_and_api_endpoints():
    """Labeled mocked-generator infrastructure test for API contracts."""
    settings = get_settings()
    bundle = load_artifacts(settings.resolve_artifact_dir())
    embedder = EmbeddingModel(settings.embedding_model)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["total_chunks"] == len(bundle.chunks)

        kb = client.get("/api/v1/knowledge")
        assert kb.status_code == 200
        assert len(kb.json()["documents"]) == 6

        # Test source lookup & 404
        first_id = bundle.chunks[0].chunk_id
        assert client.get(f"/api/v1/sources/{first_id}").status_code == 200
        assert client.get("/api/v1/sources/nonexistent_id").status_code == 404

        # Test validation 422 on empty message
        assert client.post("/api/v1/chat", json={"message": "   ", "history": []}).status_code == 422

        # Test clarification without needing LLM
        clar = client.post("/api/v1/chat", json={"message": "What is the interest rate?", "history": []})
        assert clar.status_code == 200
        assert clar.json()["status"] == "clarification"

        # Test mocked provider 503 error handling
        mock_gen = MagicMock()
        mock_gen.generate.side_effect = ProviderUnavailableError("Rate limit", status_code=503)
        app.state.pipeline = FinBasePipeline(settings, bundle, embedder, generator=mock_gen)
        err_resp = client.post(
            "/api/v1/chat",
            json={"message": "What is the foreclosure charge for a personal loan in 18 months?", "history": []},
        )
        assert err_resp.status_code == 503
        assert err_resp.json()["error_code"] == "LLM_PROVIDER_UNAVAILABLE"

        # Test caching, confidence, and relevance_score on repeated grounded query
        sample_chunk = next(
            c for c in bundle.chunks if c.source_file == "sample_5.pdf" and c.subsection == "6.2"
        )
        mock_gen_ok = MagicMock()
        mock_gen_ok.generate.return_value = GeminiStructuredOutput(
            status="answered",
            claims=[
                GeneratedClaim(
                    text="The foreclosure charge is 3% of the outstanding principal before 24 months.",
                    evidence_ids=[sample_chunk.chunk_id],
                )
            ],
        )
        app.state.pipeline = FinBasePipeline(settings, bundle, embedder, generator=mock_gen_ok)
        q = "What is the foreclosure charge for a personal loan in 18 months?"
        first = client.post("/api/v1/chat", json={"message": q, "history": []})
        assert first.status_code == 200
        first_json = first.json()
        assert first_json["status"] == "answered"
        assert first_json["cached"] is False
        assert first_json["confidence"] in ("high", "medium", "low")
        assert first_json["sources"][0]["relevance_score"] is not None
        assert 0.0 <= first_json["sources"][0]["relevance_score"] <= 1.0

        second = client.post("/api/v1/chat", json={"message": q, "history": []})
        assert second.status_code == 200
        assert second.json()["cached"] is True
        assert mock_gen_ok.generate.call_count == 1
