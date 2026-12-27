"""Offline ingestion CLI: loads 6 PDFs, chunks, embeds, builds FAISS + BM25 atomically."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf-cache")

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag.chunker import TokenAwareChunker
from app.rag.embeddings import EmbeddingModel
from app.rag.index import build_and_save_artifacts, is_up_to_date, load_artifacts
from app.rag.loader import load_all_documents
from app.rag.preprocess import preprocess_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest FinBase policy PDFs into FAISS + BM25")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if manifest is up to date")
    args = parser.parse_args()

    settings = get_settings()
    data_dir = settings.resolve_data_dir()
    artifact_dir = settings.resolve_artifact_dir()

    docs = load_all_documents(data_dir)
    if not args.force and is_up_to_date(artifact_dir, docs, settings.embedding_model, "section_aware"):
        bundle = load_artifacts(artifact_dir)
        print(
            f"Artifacts already up to date ({bundle.manifest['corpus_version']}, "
            f"{bundle.manifest['total_chunks']} chunks). Use --force to rebuild."
        )
        return

    all_elements = []
    all_warnings = []
    for doc in docs:
        elements, warnings = preprocess_document(doc)
        all_elements.extend(elements)
        all_warnings.extend(warnings)

    chunker = TokenAwareChunker(model_name=settings.embedding_model)
    chunks = chunker.chunk_elements(all_elements)

    embedder = EmbeddingModel(
        model_name=settings.embedding_model,
        revision=settings.embedding_revision or None,
    )
    bundle = build_and_save_artifacts(
        artifact_dir=artifact_dir,
        docs=docs,
        chunks=chunks,
        embedder=embedder,
        chunk_mode="section_aware",
        warnings=all_warnings,
    )

    m = bundle.manifest
    print(f"Ingestion complete: {m['corpus_version']}")
    print(f"  Pages: {m['total_pages']} across {len(docs)} documents")
    print(f"  Chunks: {m['total_chunks']} | by_type={m['counts_by_type']} | groups={m['unique_evidence_groups']}")
    print(f"  Embedding: {m['embedding_model']} ({m['embedding_dimension']}d)")
    print(f"  Warnings: {len(all_warnings)}")


if __name__ == "__main__":
    main()
