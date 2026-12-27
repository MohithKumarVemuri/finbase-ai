from __future__ import annotations

import os
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL",
    )
    embedding_revision: str = Field(default="", alias="EMBEDDING_REVISION")

    data_dir: str = Field(default="./data", alias="DATA_DIR")
    artifact_dir: str = Field(default="./artifacts", alias="ARTIFACT_DIR")

    retrieval_mode: Literal["dense", "bm25", "hybrid"] = Field(
        default="hybrid", alias="RETRIEVAL_MODE"
    )
    dense_k: int = Field(default=20, alias="DENSE_K")
    bm25_k: int = Field(default=20, alias="BM25_K")
    final_k: int = Field(default=6, alias="FINAL_K")
    rrf_k: int = Field(default=60, alias="RRF_K")
    enable_reranker: bool = Field(default=True, alias="ENABLE_RERANKER")
    max_history_turns: int = Field(default=4, alias="MAX_HISTORY_TURNS")
    cache_ttl_seconds: int = Field(default=300, alias="CACHE_TTL_SECONDS")
    cache_max_entries: int = Field(default=256, alias="CACHE_MAX_ENTRIES")

    # Calibrated evidence gate thresholds (locked after dev evaluation)
    min_dense_score: float = Field(default=0.35, alias="MIN_DENSE_SCORE")
    min_hybrid_dense_floor: float = Field(default=0.28, alias="MIN_HYBRID_DENSE_FLOOR")

    allowed_origins: str = Field(
        default="http://localhost:5173,https://finbase-ai-liard.vercel.app",
        alias="ALLOWED_ORIGINS",
    )
    allowed_origin_regex: str = Field(
        default=r"https://finbase-ai.*\.vercel\.app",
        alias="ALLOWED_ORIGIN_REGEX",
    )
    hf_home: str = Field(default="", alias="HF_HOME")
    rate_limit_per_minute: int = Field(default=30, alias="RATE_LIMIT_PER_MINUTE")
    request_timeout_seconds: int = Field(default=30, alias="REQUEST_TIMEOUT_SECONDS")

    def resolve_hf_home(self) -> str:
        if self.hf_home.strip():
            return self.hf_home.strip()
        env_val = os.environ.get("HF_HOME", "").strip()
        if env_val:
            return env_val
        if os.name == "nt" and Path("D:/").exists():
            return r"D:\hf-cache"
        return str(Path(tempfile.gettempdir()) / "hf-cache")

    def resolve_data_dir(self) -> Path:
        p = Path(self.data_dir)
        return p if p.is_absolute() else (BACKEND_ROOT / p).resolve()

    def resolve_artifact_dir(self) -> Path:
        p = Path(self.artifact_dir)
        return p if p.is_absolute() else (BACKEND_ROOT / p).resolve()

    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
