# FinBase AI — API Reference

Interactive OpenAPI/Swagger documentation is available at `GET /docs` when the backend is running.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check (`{"status": "ok"}`) |
| `GET` | `/ready` | Index & model readiness check (returns `503` if artifacts are not loaded) |
| `GET` | `/api/v1/knowledge` | Lists all 6 indexed PDFs, categories, page counts, chunk counts, and `corpus_version` |
| `POST` | `/api/v1/chat` | Grounded RAG question answering with follow-up history and source citations |
| `GET` | `/api/v1/sources/{chunk_id}` | Retrieves verified excerpt and provenance for an approved `chunk_id` |
| `GET` | `/api/v1/evaluation` | Returns latest verified evaluation metrics (or `available: false` before evaluation) |

## Example `POST /api/v1/chat`

**Request:**
```json
{
  "message": "What is the foreclosure charge if I close my personal loan in 18 months?",
  "history": []
}
```

**Error Responses:**
- `422 Unprocessable Entity`: Empty or oversized message/history
- `429 Too Many Requests`: Per-client rate limit exceeded (`RATE_LIMIT_PER_MINUTE`)
- `503 Service Unavailable` / `504 Gateway Timeout`: Index unready or LLM provider unavailable/rate-limited/timed out (returns typed `ErrorResponse` with `error_code`, `message`, and `request_id`)
