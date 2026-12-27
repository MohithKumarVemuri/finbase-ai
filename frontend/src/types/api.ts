export type ChatStatus = "answered" | "partial" | "not_found" | "clarification";

export interface HistoryTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ClaimItem {
  text: string;
  source_ids: string[];
}

export interface SourceItem {
  id: string;
  document: string;
  document_title: string;
  document_code: string;
  category: string;
  page_start: number;
  page_end: number;
  section: string | null;
  subsection: string | null;
  heading: string | null;
  content_type: string;
  faq_id: string | null;
  policy_codes: string[];
  excerpt: string;
  relevance_score?: number | null;
}

export interface ChatResponse {
  status: ChatStatus;
  answer: string;
  claims: ClaimItem[];
  sources: SourceItem[];
  request_id: string;
  latency_ms: number | null;
  standalone_query?: string | null;
  confidence?: "high" | "medium" | "low" | null;
  cached?: boolean;
}

export interface KnowledgeDocInfo {
  source_file: string;
  document_title: string;
  document_code: string;
  effective_date: string;
  category: string;
  page_count: number;
  chunk_count: number;
  sha256: string;
}

export interface KnowledgeResponse {
  corpus_version: string;
  embedding_model: string;
  retrieval_mode: string;
  total_pages: number;
  total_chunks: number;
  documents: KnowledgeDocInfo[];
}

export interface EvaluationResponse {
  available: boolean;
  message?: string;
  dev_retrieval_compare?: Array<Record<string, unknown>> | null;
  test_retrieval?: Record<string, unknown> | null;
  test_generation?: Record<string, unknown> | null;
}
