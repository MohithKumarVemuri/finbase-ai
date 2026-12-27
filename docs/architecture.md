# FinBase AI — System Architecture

> **Demo Notice:** FinBase AI is a policy-grounded document-support demo built on six supplied FinBase PDF manuals (`sample_1.pdf`–`sample_6.pdf`). It is not a live bank, financial advisor, or transaction execution system.

## End-to-End Architecture

```mermaid
flowchart TD
    A[Six FinBase policy PDFs] --> B[PyMuPDF spans + find_tables]
    B --> C[ZapfDingbats INR normalization + section mapping]
    C --> D[Token-aware chunks + provenance]
    D --> E[all-MiniLM-L6-v2 384-d embeddings]
    D --> F[BM25Okapi lexical index]
    E --> G[FAISS IndexFlatIP persisted]
    H[React + TypeScript UI] --> I[FastAPI /api/v1/chat]
    I --> J[Follow-up query resolution]
    J --> G
    J --> F
    G --> K[Hybrid RRF + evidence grouping]
    F --> K
    K --> L[Primary policy expansion + top-6 selection]
    L --> M[Evidence & ambiguity gate]
    M --> N[Gemini Flash structured JSON generation]
    M --> O[Abstain / Clarify]
    N --> P[Citation ID & numeric validation]
    P --> Q[Grounded answer + hydrated sources]
    O --> Q
    Q --> H
```

## Key Design Decisions

1. **Offline vs. Online Separation**: PDF parsing, table reconstruction, chunking, embedding, and FAISS/BM25 indexing run offline via `python -m scripts.ingest`. Online queries only encode the user query, retrieve top-K chunks, and call Gemini.
2. **Local CPU Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalized float32) runs locally on CPU with zero embedding API quota dependency.
3. **Exact Vector Search + Lexical Hybrid (RRF)**: Given the 152-page corpus (896 chunks), exact `faiss.IndexFlatIP` + `BM25Okapi` fused via Reciprocal Rank Fusion (`rrf_k=60`) preserves both semantic similarity and exact financial codes (`U69`, `PAY-ERR-401`, `SAV-OPS-402`, `PL-CORE`).
4. **No Hallucinated Citations**: The LLM receives `[EVIDENCE id=...]` blocks and returns `claims: [{text, evidence_ids}]`. The backend validates every ID against retrieved context, checks key numeric tokens, and hydrates document titles, pages, and sections from trusted server metadata.
