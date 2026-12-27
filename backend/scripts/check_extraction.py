"""Gate 2 verification: automated extraction & chunking quality checks + visual sample dump."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\hf-cache")

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag.chunker import TokenAwareChunker
from app.rag.loader import load_all_documents
from app.rag.preprocess import preprocess_document


def main() -> None:
    settings = get_settings()
    data_dir = settings.resolve_data_dir()
    docs = load_all_documents(data_dir)

    all_elements = []
    all_warnings = []
    total_pages = 0
    doc_page_counts = {}
    faq_by_doc: dict[str, set[str]] = {}

    for doc in docs:
        total_pages += doc.page_count
        doc_page_counts[doc.source_file] = doc.page_count
        elements, warnings = preprocess_document(doc)
        all_elements.extend(elements)
        all_warnings.extend(warnings)
        faq_by_doc[doc.source_file] = {
            el.faq_id for el in elements if el.faq_id is not None
        }

    assert total_pages == 152, f"Expected 152 pages, got {total_pages}"
    for fname, faqs in faq_by_doc.items():
        assert len(faqs) == 100, f"{fname}: expected 100 FAQ IDs, got {len(faqs)}"

    chunker = TokenAwareChunker(model_name=settings.embedding_model)
    chunks = chunker.chunk_elements(all_elements)

    max_tok = 0
    for c in chunks:
        assert c.text.strip(), f"Empty chunk {c.chunk_id}"
        assert "Table of Contents" not in c.text, f"TOC chunk leaked: {c.chunk_id}"
        assert 1 <= c.page_start <= c.page_end <= doc_page_counts[c.source_file], (
            f"Out of bounds page {c.page_start}-{c.page_end} in {c.source_file}"
        )
        assert c.token_count <= 240, f"Token limit exceeded: {c.token_count}"
        max_tok = max(max_tok, c.token_count)

    dup_groups = len({c.evidence_group for c in chunks})
    table_chunks = sum(1 for c in chunks if c.content_type == "table")
    faq_chunks = sum(1 for c in chunks if c.content_type == "faq")
    policy_chunks = sum(1 for c in chunks if c.content_type == "policy")

    print(f"PASSED: 6 PDFs, {total_pages} pages, 600 FAQ IDs")
    print(
        f"Chunks: total={len(chunks)} (policy={policy_chunks}, table={table_chunks}, faq={faq_chunks}), "
        f"unique_evidence_groups={dup_groups}, max_tokens={max_tok}"
    )
    print(f"Warnings ({len(all_warnings)}):")
    for w in all_warnings[:10]:
        print(f"  - {w}")

    # Sample inspection for Gate 2 manual comparison
    targets = [
        ("sample_1.pdf", 1),
        ("sample_2.pdf", 2),
        ("sample_2.pdf", 8),
        ("sample_3.pdf", 9),
        ("sample_4.pdf", 2),
        ("sample_5.pdf", 3),
        ("sample_5.pdf", 9),
        ("sample_6.pdf", 2),
    ]
    for fname, pno in targets:
        print(f"\n--- SAMPLE {fname} page {pno} ---")
        matches = [c for c in chunks if c.source_file == fname and c.page_start <= pno <= c.page_end]
        for m in matches[:3]:
            print(f"[{m.content_type} | sec={m.subsection or m.section} | p{m.page_start}-{m.page_end} | tok={m.token_count}]")
            print(m.text[:320].replace("\n", " / "))


if __name__ == "__main__":
    main()
