# FinBase AI — 5-Minute Explanation & Demo Script

**Target duration:** ≤ 5:00 minutes

## 0:00–0:30 — Problem & Dataset
- Introduce FinBase AI: a policy-grounded customer support assistant over 6 FinBase financial PDFs (Fixed Deposits & Wealth, Payments/UPI, Credit Cards, Savings Accounts, Personal Loans, KYC & Security — 152 pages, 600 FAQs).
- Explain why generic LLM chat fails in FinTech (hallucinated rates/fees, outdated rules, no source traceability) and why grounded RAG with explicit abstention is required.

## 0:30–1:15 — System Architecture
- Show `docs/architecture.md` Mermaid diagram.
- Highlight offline vs. online separation: offline ingestion (`scripts/ingest.py`) builds `index.faiss`, `chunks.jsonl`, `bm25_tokens.jsonl`, and `manifest.json` once; online FastAPI queries only encode the question, run hybrid RRF retrieval, gate evidence, and call Gemini with structured JSON output.

## 1:15–2:00 — Data Preprocessing & Chunking
- Show `docs/data-quality.md`: ZapfDingbats `I`/`■` → `₹` normalization without corrupting genuine English `I`; multi-page table header inheritance; preserving malformed numerals verbatim; skipping TOC-only blocks; section-aware token-bounded chunking (`<= 240` tokens for MiniLM's 256-token limit) with `evidence_group` deduplication.

## 2:00–2:40 — Embeddings, Hybrid Retrieval & Citation Validation
- Local CPU `all-MiniLM-L6-v2` (384-d, L2-normalized) + FAISS `IndexFlatIP` + `BM25Okapi` fused via RRF (`k=60`).
- Grounded Gemini prompt returning `claims: [{text, evidence_ids}]`, followed by server-side ID validation, numeric token checks, and metadata hydration.

## 2:40–3:20 — Evaluation & Trade-offs
- Walk through `dev` baseline comparison (`recursive_dense` Hit@5 `0.467` → `section_hybrid_rrf` Hit@5 `0.800`, MRR@5 `0.733`) and frozen `test` retrieval (`Hit@5=0.872`, `MRR@5=0.800`, `p50=27.8ms`).
- Mention honest trade-offs (retrieval-only gate vs. LLM abstention on lexical near-misses).

## 3:20–4:30 — Live Application Demo
1. **Personal Loan Foreclosure**: *"What is the foreclosure charge if I close my personal loan in 18 months?"* → `3% + 18% GST`, click citation `[1]` to inspect `sample_5.pdf` Section 6.2 / Section 21.
2. **Follow-up**: *"What about after 26 months?"* → `1.5% + 18% GST`.
3. **UPI Cooling Period / Error Code**: *"What is the UPI transfer limit during the first 24 hours after resetting my PIN?"* → `₹5,000`.
4. **Explicit Exclusion**: *"Can I trade Bitcoin on FinBase?"* → `answered` with `sample_1.pdf` Section 22 citation.
5. **Absent Policy**: *"Does FinBase offer a 30-year home loan?"* → clear `not_found` abstention.

## 4:30–5:00 — Challenges & Future Improvements
- Challenges: ZapfDingbats currency encoding, repeated FAQ templates overshadowing primary policy sections, multi-page tables.
- Future improvements: cross-encoder reranking if host memory permits, and full held-out LLM + RAGAS audit once production quota is attached.
