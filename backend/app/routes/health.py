from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request):
    from app.main import ensure_pipeline

    pipeline = ensure_pipeline(request.app)
    if pipeline is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "message": "Knowledge index is not loaded."},
        )
    m = pipeline.bundle.manifest
    return {
        "status": "ready",
        "corpus_version": m.get("corpus_version"),
        "total_chunks": m.get("total_chunks"),
        "embedding_model": m.get("embedding_model"),
    }
