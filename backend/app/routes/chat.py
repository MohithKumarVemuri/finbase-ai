from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from app.rag.generator import ProviderUnavailableError
from app.schemas import ChatRequest, ChatResponse, ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["chat"])
logger = logging.getLogger("finbase.chat")


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
)
def chat(payload: ChatRequest, request: Request):
    rid = uuid.uuid4().hex[:12]
    limiter = getattr(request.app.state, "rate_limiter", None)
    client_ip = request.client.host if request.client else "unknown"
    if limiter is not None and not limiter.allow(client_ip):
        return JSONResponse(
            status_code=429,
            content=ErrorResponse(
                error_code="RATE_LIMIT_EXCEEDED",
                message="Too many requests. Please wait a moment and try again.",
                request_id=rid,
            ).model_dump(),
        )

    from app.main import ensure_pipeline

    pipeline = ensure_pipeline(request.app)
    if pipeline is None:
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                error_code="INDEX_NOT_READY",
                message="Knowledge base index is unavailable.",
                request_id=rid,
            ).model_dump(),
        )

    msg = payload.message.strip()
    if not msg:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    try:
        resp = pipeline.answer(msg, history=payload.history, request_id=rid)
        logger.info(
            "request_id=%s status=%s confidence=%s cached=%s sources=%d latency_ms=%.1f query=%r",
            rid,
            resp.status,
            resp.confidence,
            resp.cached,
            len(resp.sources),
            resp.latency_ms or 0.0,
            resp.standalone_query or "",
        )
        return resp
    except ProviderUnavailableError as exc:
        logger.warning("request_id=%s provider_error=%s code=%d", rid, exc, exc.status_code)
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(
                error_code="LLM_PROVIDER_UNAVAILABLE",
                message=str(exc),
                request_id=rid,
            ).model_dump(),
        )
