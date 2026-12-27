from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from app.rag.chunker import DocumentChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.loader import LoadedDocument

# Preserve codes (FB-POL-..., U69, PAY-ERR-401), T+2, p.a., percentages, currency
BM25_TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:-[A-Za-z0-9]+)+"      # hyphenated codes like FB-POL-PL-2026-V4, PAY-ERR-401
    r"|[A-Za-z]+\+\d+"                  # T+2, T+1
    r"|\d+(?:\.\d+)?%"                  # 3.49%, 18%
    r"|₹?\d[\d,]*(?:\.\d+)?"            # ₹1,00,000, 1,00,000, 60
    r"|[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*" # words, p.a., 6.2
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Deterministic punctuation-aware tokenization preserving financial codes, amounts, and rates."""
    tokens: list[str] = []
    for raw in BM25_TOKEN_RE.findall(text):
        low = raw.lower()
        tokens.append(low)
        # Also index comma/currency-stripped numeric form for ₹1,00,000 -> 100000
        if "₹" in low or "," in low:
            stripped = low.replace("₹", "").replace(",", "")
            if stripped and stripped != low:
                tokens.append(stripped)
        # Split hyphenated code parts too so partial code queries match
        if "-" in low:
            for part in low.split("-"):
                if len(part) >= 2:
                    tokens.append(part)
    return tokens


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class IndexBundle:
    faiss_index: faiss.IndexFlatIP
    chunks: list[DocumentChunk]
    chunk_by_id: dict[str, DocumentChunk]
    bm25: BM25Okapi
    manifest: dict[str, Any]


def is_up_to_date(
    artifact_dir: Path,
    docs: list[LoadedDocument],
    embedding_model: str,
    chunk_mode: str = "section_aware",
) -> bool:
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("embedding_model") != embedding_model:
            return False
        if manifest.get("chunk_mode") != chunk_mode:
            return False
        doc_hashes = {d.source_file: d.sha256 for d in docs}
        if manifest.get("source_hashes") != doc_hashes:
            return False
        for rel, expected_sha in manifest.get("artifact_hashes", {}).items():
            fpath = artifact_dir / rel
            if not fpath.exists() or _file_sha256(fpath) != expected_sha:
                return False
        return True
    except Exception:
        return False


def build_and_save_artifacts(
    artifact_dir: Path,
    docs: list[LoadedDocument],
    chunks: list[DocumentChunk],
    embedder: EmbeddingModel,
    chunk_mode: str = "section_aware",
    warnings: list[str] | None = None,
) -> IndexBundle:
    """Build FAISS + BM25 corpus atomically into a temp dir, validate, and swap into artifact_dir."""
    if not chunks:
        raise ValueError("Cannot build index from empty chunk list")

    texts = [c.text for c in chunks]
    vectors = embedder.encode_texts(texts, batch_size=32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    if index.ntotal != len(chunks):
        raise RuntimeError(f"FAISS ntotal ({index.ntotal}) != chunk count ({len(chunks)})")

    tokenized_corpus = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized_corpus)

    artifact_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="artifacts_tmp_", dir=str(artifact_dir.parent)))
    try:
        faiss_path = tmp_dir / "index.faiss"
        chunks_path = tmp_dir / "chunks.jsonl"
        bm25_path = tmp_dir / "bm25_tokens.jsonl"
        manifest_path = tmp_dir / "manifest.json"

        faiss.write_index(index, str(faiss_path))

        with chunks_path.open("w", encoding="utf-8") as cf:
            for c in chunks:
                cf.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

        with bm25_path.open("w", encoding="utf-8") as bf:
            for c, toks in zip(chunks, tokenized_corpus):
                bf.write(json.dumps({"chunk_id": c.chunk_id, "tokens": toks}, ensure_ascii=False) + "\n")

        counts_by_type: dict[str, int] = {}
        counts_by_cat: dict[str, int] = {}
        for c in chunks:
            counts_by_type[c.content_type] = counts_by_type.get(c.content_type, 0) + 1
            counts_by_cat[c.category] = counts_by_cat.get(c.category, 0) + 1

        corpus_sig = hashlib.sha256(
            "|".join(f"{d.source_file}:{d.sha256}" for d in sorted(docs, key=lambda x: x.source_file)).encode("utf-8")
        ).hexdigest()[:16]

        manifest = {
            "corpus_version": f"finbase-{corpus_sig}",
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
            "chunk_mode": chunk_mode,
            "embedding_model": embedder.model_name,
            "embedding_revision": embedder.revision,
            "embedding_dimension": dim,
            "total_pages": sum(d.page_count for d in docs),
            "total_chunks": len(chunks),
            "counts_by_type": counts_by_type,
            "counts_by_category": counts_by_cat,
            "unique_evidence_groups": len({c.evidence_group for c in chunks}),
            "source_hashes": {d.source_file: d.sha256 for d in docs},
            "documents": [
                {
                    "source_file": d.source_file,
                    "document_title": d.document_title,
                    "document_code": d.document_code,
                    "effective_date": d.effective_date,
                    "category": d.category,
                    "page_count": d.page_count,
                    "chunk_count": counts_by_cat.get(d.category, 0),
                    "sha256": d.sha256,
                }
                for d in docs
            ],
            "warnings": warnings or [],
            "artifact_hashes": {
                "index.faiss": _file_sha256(faiss_path),
                "chunks.jsonl": _file_sha256(chunks_path),
                "bm25_tokens.jsonl": _file_sha256(bm25_path),
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        if artifact_dir.exists():
            shutil.rmtree(artifact_dir)
        os.replace(tmp_dir, artifact_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return IndexBundle(
        faiss_index=index,
        chunks=chunks,
        chunk_by_id={c.chunk_id: c for c in chunks},
        bm25=bm25,
        manifest=manifest,
    )


def load_artifacts(artifact_dir: Path) -> IndexBundle:
    """Load and validate persisted FAISS index, chunks, and BM25 token corpus."""
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Artifact manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel, expected_sha in manifest.get("artifact_hashes", {}).items():
        fpath = artifact_dir / rel
        if not fpath.exists():
            raise FileNotFoundError(f"Missing artifact file: {fpath}")
        actual_sha = _file_sha256(fpath)
        if actual_sha != expected_sha:
            raise ValueError(f"Artifact checksum mismatch for {rel}: {actual_sha} != {expected_sha}")

    index = faiss.read_index(str(artifact_dir / "index.faiss"))
    chunks: list[DocumentChunk] = []
    with (artifact_dir / "chunks.jsonl").open("r", encoding="utf-8") as cf:
        for line in cf:
            if line.strip():
                chunks.append(DocumentChunk.from_dict(json.loads(line)))

    if index.ntotal != len(chunks):
        raise ValueError(f"Index/chunk count mismatch: {index.ntotal} != {len(chunks)}")

    tokenized_corpus: list[list[str]] = []
    with (artifact_dir / "bm25_tokens.jsonl").open("r", encoding="utf-8") as bf:
        for idx, line in enumerate(bf):
            if line.strip():
                rec = json.loads(line)
                if rec["chunk_id"] != chunks[idx].chunk_id:
                    raise ValueError(f"BM25 alignment mismatch at row {idx}")
                tokenized_corpus.append(rec["tokens"])

    bm25 = BM25Okapi(tokenized_corpus)
    return IndexBundle(
        faiss_index=index,
        chunks=chunks,
        chunk_by_id={c.chunk_id: c for c in chunks},
        bm25=bm25,
        manifest=manifest,
    )


def ensure_artifacts(
    data_dir: Path,
    artifact_dir: Path,
    embedder: EmbeddingModel,
) -> IndexBundle:
    """Load persisted artifacts, or provision them from data_dir if missing/invalid."""
    try:
        return load_artifacts(artifact_dir)
    except Exception:
        pass

    from app.rag.chunker import TokenAwareChunker
    from app.rag.loader import load_all_documents
    from app.rag.preprocess import preprocess_document

    target_dir = artifact_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        probe = target_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
    except OSError:
        target_dir = Path(tempfile.gettempdir()) / "finbase-artifacts"
        if (target_dir / "manifest.json").exists():
            try:
                return load_artifacts(target_dir)
            except Exception:
                pass

    docs = load_all_documents(data_dir)
    all_elements = []
    all_warnings = []
    for doc in docs:
        elements, warnings = preprocess_document(doc)
        all_elements.extend(elements)
        all_warnings.extend(warnings)

    chunker = TokenAwareChunker(model_name=embedder.model_name)
    chunks = chunker.chunk_elements(all_elements)
    return build_and_save_artifacts(
        artifact_dir=target_dir,
        docs=docs,
        chunks=chunks,
        embedder=embedder,
        chunk_mode="section_aware",
        warnings=all_warnings,
    )
