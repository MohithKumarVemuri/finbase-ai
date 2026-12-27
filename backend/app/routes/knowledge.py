from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.schemas import KnowledgeDocInfo, KnowledgeResponse, SourceItem

router = APIRouter(prefix="/api/v1", tags=["knowledge"])


@router.get("/knowledge", response_model=KnowledgeResponse)
def get_knowledge(request: Request) -> KnowledgeResponse:
    from app.main import ensure_pipeline

    pipeline = ensure_pipeline(request.app)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Knowledge index is not loaded.")

    m = pipeline.bundle.manifest
    docs = [KnowledgeDocInfo(**d) for d in m.get("documents", [])]
    return KnowledgeResponse(
        corpus_version=m.get("corpus_version", ""),
        embedding_model=m.get("embedding_model", ""),
        retrieval_mode=pipeline.settings.retrieval_mode,
        total_pages=m.get("total_pages", 0),
        total_chunks=m.get("total_chunks", 0),
        documents=docs,
    )


@router.get("/sources/{chunk_id}", response_model=SourceItem)
def get_source_by_id(chunk_id: str, request: Request) -> SourceItem:
    from app.main import ensure_pipeline

    pipeline = ensure_pipeline(request.app)
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Knowledge index is not loaded.")

    chunk = pipeline.bundle.chunk_by_id.get(chunk_id)
    if chunk is None:
        raise HTTPException(status_code=404, detail="Source chunk not found.")

    return SourceItem(
        id=chunk.chunk_id,
        document=chunk.source_file,
        document_title=chunk.document_title,
        document_code=chunk.document_code,
        category=chunk.category,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        section=chunk.section,
        subsection=chunk.subsection,
        heading=chunk.heading,
        content_type=chunk.content_type,
        faq_id=chunk.faq_id,
        policy_codes=chunk.policy_codes,
        excerpt=chunk.text,
    )
