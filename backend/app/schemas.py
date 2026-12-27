from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class HistoryTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[HistoryTurn] = Field(default_factory=list, max_length=12)
    session_id: Optional[str] = Field(default=None, max_length=128)


class ClaimItem(BaseModel):
    text: str
    source_ids: list[str] = Field(default_factory=list)


class SourceItem(BaseModel):
    id: str
    document: str
    document_title: str
    document_code: str
    category: str
    page_start: int
    page_end: int
    section: Optional[str] = None
    subsection: Optional[str] = None
    heading: Optional[str] = None
    content_type: str
    faq_id: Optional[str] = None
    policy_codes: list[str] = Field(default_factory=list)
    excerpt: str
    relevance_score: Optional[float] = None


class ChatResponse(BaseModel):
    status: Literal["answered", "partial", "not_found", "clarification"]
    answer: str
    claims: list[ClaimItem] = Field(default_factory=list)
    sources: list[SourceItem] = Field(default_factory=list)
    request_id: str
    latency_ms: Optional[float] = None
    standalone_query: Optional[str] = None
    confidence: Optional[Literal["high", "medium", "low"]] = None
    cached: bool = False


class ErrorResponse(BaseModel):
    error_code: str
    message: str
    request_id: Optional[str] = None


class KnowledgeDocInfo(BaseModel):
    source_file: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    page_count: int
    chunk_count: int
    sha256: str


class KnowledgeResponse(BaseModel):
    corpus_version: str
    embedding_model: str
    retrieval_mode: str
    total_pages: int
    total_chunks: int
    documents: list[KnowledgeDocInfo]
