# FinBase AI — Policy-Grounded Customer Support Assistant

> **Demo Notice:** This application is a RAG document-support demo grounded exclusively in six supplied FinBase policy PDFs (`sample_1.pdf`–`sample_6.pdf`). It is not a live bank, financial advisor, or transaction execution tool.

## Features
- **Offline Document Ingestion**: PyMuPDF span & table extraction, font-verified `₹` currency normalization, multi-page table continuation handling, TOC filtering, and token-aware section/FAQ chunking (`<= 240` tokens).
- **Hybrid Retrieval (FAISS + BM25 RRF)**: `sentence-transformers/all-MiniLM-L6-v2` (384-d, L2-normalized) in `faiss.IndexFlatIP` combined with punctuation-aware `BM25Okapi` via Reciprocal Rank Fusion (`rrf_k=60`), FAQ duplicate grouping, and primary-policy expansion.
- **Grounded Generation & Citation Validation**: Structured JSON output via `google-genai` (Gemini Flash), strict server-side citation ID validation, numeric token checks, and PII redaction.
- **Explicit Abstention & Follow-ups**: Resolves elliptical follow-up questions, asks for clarification on ambiguous queries, cites explicit product exclusions (`sample_1.pdf` §22), and abstains when policy evidence is absent.
- **React + TypeScript UI**: Clean chat interface with clickable inline `[1]` reference markers, interactive Evidence Panel, Knowledge Base inspector, and Evaluation dashboard.

## Repository Layout
```text
finbase-ai/
  backend/
    app/            # FastAPI app, routes, RAG pipeline, services
    scripts/        # ingest.py, evaluate.py, check_extraction.py, audit_pdfs.py
    data/           # Place sample_1.pdf .. sample_6.pdf here
    artifacts/      # Generated index.faiss, chunks.jsonl, bm25_tokens.jsonl, manifest.json
    evaluation/     # dev.jsonl (18), test.jsonl (42), rubric.md, results/
    tests/          # Pytest unit & API integration tests
  frontend/         # React + TypeScript + Vite + Tailwind CSS
  docs/             # architecture.md, data-quality.md, api.md, evaluation.md, demo-script.md
```

## Setup & Run (Windows PowerShell)

### 1. Backend
Place the six FinBase PDFs (`sample_1.pdf` through `sample_6.pdf`) inside `backend/data/`.

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Set GEMINI_API_KEY in .env
python -m scripts.ingest
python -m pytest -q
python -m uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (second terminal)
```powershell
cd frontend
npm ci
Copy-Item .env.example .env
npm run dev
```
Open `http://localhost:5173`. Backend Swagger docs are at `http://localhost:8000/docs`.

### Linux / macOS Equivalent
Replace `.\.venv\Scripts\Activate.ps1` with `source .venv/bin/activate` and `Copy-Item` with `cp`.

## Evaluation Commands
```powershell
cd backend
python -m scripts.evaluate --split dev --retrieval-only --compare
python -m scripts.evaluate --split test --retrieval-only
python -m scripts.evaluate --split test --generate   # requires GEMINI_API_KEY
```

### Held-Out Test Evaluation Results (`backend/evaluation/test.jsonl`, 42 cases)
Measured end-to-end with `gemini-2.5-flash` and `hybrid` retrieval (`backend/evaluation/results/test_generation_summary.json`):
- **Completed / Errors**: `42 / 42` (`0` errors)
- **Strict Fact Pass Rate**: `87.18%` (`0.8718`)
- **Citation ID Validity**: `100%` (`1.0`)
- **Abstention & Clarification Accuracy**: `100%` (`1.0`)
- **Latency**: `p50 = 1696.17 ms`, `p95 = 10857.79 ms`

## Live Deployment (Vercel)
- **Frontend**: https://finbase-ai-liard.vercel.app
- **Backend API**: https://finbase-ai-api.vercel.app (Swagger docs at https://finbase-ai-api.vercel.app/docs)

### Vercel Deployment Notes
- **Backend (`finbase-ai-api`)**: Root directory `backend`, framework `fastapi`, `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` (with CPU-only PyTorch in `backend/requirements.txt`), `HF_HOME=/tmp/hf-cache`, `GEMINI_API_KEY`, and `ALLOWED_ORIGINS=http://localhost:5173,https://finbase-ai-liard.vercel.app`. Prebuilt `backend/artifacts/` are bundled and `ensure_artifacts()` auto-provisions if missing.
- **Frontend (`finbase-ai`)**: Root directory `frontend`, framework `vite`, `VITE_API_BASE_URL=https://finbase-ai-api.vercel.app`.

See [docs/evaluation.md](docs/evaluation.md) for full measured results, [docs/architecture.md](docs/architecture.md) for system design, [docs/data-quality.md](docs/data-quality.md) for the dataset audit, and [docs/api.md](docs/api.md) for API contracts.
