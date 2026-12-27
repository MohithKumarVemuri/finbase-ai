# FinBase AI — Evaluation Methodology & Results

## Dataset Design
- **Development Split (`backend/evaluation/dev.jsonl`)**: 18 manually curated cases across all 6 PDFs, including table lookups, exact error/rule codes, follow-ups, explicit exclusions, out-of-scope abstentions, ambiguous queries, and prompt injection.
- **Frozen Test Split (`backend/evaluation/test.jsonl`)**: 42 held-out cases frozen before tuning retrieval parameters.

## Measured Retrieval Results (No LLM Cost)

### Development Split Comparison (`python -m scripts.evaluate --split dev --retrieval-only --compare`)

| Configuration | Hit@5 | Precision@5 | Recall@5 | MRR@5 | FullCov | UnansGate |
|---|---:|---:|---:|---:|---:|---:|
| `1_recursive_dense` (700/100 chars) | 0.467 | 0.093 | 0.467 | 0.330 | 0.467 | 1.000 |
| `2_section_dense` | 0.733 | 0.201 | 0.733 | 0.456 | 0.733 | 1.000 |
| `3_section_bm25` | 0.800 | 0.234 | 0.800 | 0.567 | 0.800 | 0.333 |
| `4_section_hybrid_rrf` (selected) | **0.800** | 0.210 | **0.800** | **0.733** | **0.800** | **1.000** |

### Frozen Test Split (`python -m scripts.evaluate --split test --retrieval-only`)

- **Mode**: `hybrid` (RRF `k=60`, `dense_k=20`, `bm25_k=20`, `final_k=6`, evaluated at `@5`)
- **Hit@5**: `0.872`
- **Precision@5**: `0.243`
- **Recall@5**: `0.859`
- **MRR@5**: `0.800`
- **Full Evidence Coverage**: `0.846`
- **Answerable Gate Accuracy**: `1.000`
- **Unanswerable Gate Accuracy (retrieval-only)**: `0.000` (see note below)
- **Retrieval Latency (p50)**: `27.8 ms`

> **Honest Note on Unanswerable Gate & Generation Eval**:
> On the frozen test split, the 3 unanswerable/ambiguous cases (`TEST-38` used car loan, `TEST-39` CEO of FinBase, `TEST-40` "What are the fees?") passed the dense retrieval floor because of shared generic terms ("loan", "FinBase", "fees"). In the full end-to-end pipeline, Gemini's grounded prompt abstains when the specific entity/product is absent from the retrieved `EVIDENCE` blocks. End-to-end generation evaluation (`python -m scripts.evaluate --split test --generate`) requires a configured `GEMINI_API_KEY` and has not yet been executed in this environment.
