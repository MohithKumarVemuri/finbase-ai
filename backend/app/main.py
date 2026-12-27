from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.rag.embeddings import EmbeddingModel
from app.rag.index import load_artifacts
from app.rag.pipeline import FinBasePipeline
from app.routes import chat, evaluation, health, knowledge
from app.services.rate_limit import SlidingWindowRateLimiter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("finbase.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    os.environ.setdefault("HF_HOME", r"D:\hf-cache")
    app.state.settings = settings
    app.state.rate_limiter = SlidingWindowRateLimiter(
        max_requests=settings.rate_limit_per_minute,
        window_seconds=60,
    )
    try:
        artifact_dir = settings.resolve_artifact_dir()
        bundle = load_artifacts(artifact_dir)
        embedder = EmbeddingModel(
            model_name=settings.embedding_model,
            revision=settings.embedding_revision or None,
        )
        app.state.pipeline = FinBasePipeline(
            settings=settings,
            bundle=bundle,
            embedder=embedder,
        )
        logger.info(
            "Loaded corpus=%s chunks=%d mode=%s",
            bundle.manifest.get("corpus_version"),
            bundle.manifest.get("total_chunks"),
            settings.retrieval_mode,
        )
    except Exception as exc:
        logger.error("Failed to load artifacts at startup: %s", exc)
        app.state.pipeline = None
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="FinBase AI — Policy-Grounded Customer Support Assistant",
        description="Demo RAG assistant grounded exclusively in six FinBase policy PDFs.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list(),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.include_router(health.router)
    app.include_router(knowledge.router)
    app.include_router(chat.router)
    app.include_router(evaluation.router)
    return app


app = create_app()
