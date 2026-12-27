from __future__ import annotations

import os
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Wrapper around SentenceTransformer ensuring unit-L2 normalized float32 CPU embeddings."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        revision: str | None = None,
    ) -> None:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        kwargs = {"device": "cpu"}
        if revision:
            kwargs["revision"] = revision
        self.model_name = model_name
        self.revision = revision or ""
        self.model = SentenceTransformer(model_name, **kwargs)
        self.dimension: int = int(self.model.get_sentence_embedding_dimension() or 384)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        arr = np.asarray(vecs, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.dimension:
            raise ValueError(f"Expected shape (N, {self.dimension}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite values detected in generated embeddings")
        return arr

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_texts([query], batch_size=1)
