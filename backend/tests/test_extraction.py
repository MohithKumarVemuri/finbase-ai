from __future__ import annotations

import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag.chunker import TokenAwareChunker
from app.rag.loader import load_all_documents
from app.rag.preprocess import preprocess_document


def test_all_six_pdfs_loaded_and_audited():
    settings = get_settings()
    docs = load_all_documents(settings.resolve_data_dir())
    assert len(docs) == 6
    assert sum(d.page_count for d in docs) == 152

    all_elements = []
    for doc in docs:
        els, _ = preprocess_document(doc)
        all_elements.extend(els)
        faq_ids = {e.faq_id for e in els if e.faq_id}
        assert len(faq_ids) == 100, f"{doc.source_file} expected 100 FAQs"

    chunker = TokenAwareChunker(model_name=settings.embedding_model)
    chunks = chunker.chunk_elements(all_elements)
    assert len(chunks) > 500
    for c in chunks:
        assert c.text.strip()
        assert "Table of Contents" not in c.text
        assert c.token_count <= 240
        assert 1 <= c.page_start <= c.page_end


def test_currency_normalization_preserves_genuine_letter_i():
    settings = get_settings()
    docs = load_all_documents(settings.resolve_data_dir())
    s1 = next(d for d in docs if d.source_file == "sample_1.pdf")
    els, _ = preprocess_document(s1)
    sec1_text = " ".join(e.text for e in els if e.section == "1")
    assert "₹1,000" in sec1_text
    assert "₹50,00,000" in sec1_text
    assert "8.00% p.a." in sec1_text
    # Ensure normal English words starting with I are not corrupted
    all_text = " ".join(e.text for e in els)
    assert "If a Fixed Deposit" in all_text or "Income Tax" in all_text
