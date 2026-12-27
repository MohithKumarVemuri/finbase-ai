import type { ChatResponse, EvaluationResponse, HistoryTurn, KnowledgeResponse } from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  errorCode: string;
  constructor(status: number, errorCode: string, message: string) {
    super(message);
    this.status = status;
    this.errorCode = errorCode;
  }
}

async function handleJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new ApiError(
      res.status,
      data.error_code || "HTTP_ERROR",
      data.message || data.detail || `Request failed with status ${res.status}`
    );
  }
  return data as T;
}

export async function sendChat(message: string, history: HistoryTurn[]): Promise<ChatResponse> {
  const res = await fetch(`${API_BASE}/api/v1/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history }),
  });
  return handleJson<ChatResponse>(res);
}

export async function fetchKnowledge(): Promise<KnowledgeResponse> {
  const res = await fetch(`${API_BASE}/api/v1/knowledge`);
  return handleJson<KnowledgeResponse>(res);
}

export async function fetchEvaluation(): Promise<EvaluationResponse> {
  const res = await fetch(`${API_BASE}/api/v1/evaluation`);
  return handleJson<EvaluationResponse>(res);
}

export async function fetchHealth(): Promise<{ status: string }> {
  const res = await fetch(`${API_BASE}/health`);
  return handleJson<{ status: string }>(res);
}
