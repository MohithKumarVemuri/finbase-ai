from __future__ import annotations

import re
from typing import Any

from app.rag.chunker import DocumentChunk
from app.rag.generator import GeminiStructuredOutput
from app.schemas import ClaimItem, SourceItem

# Patterns for unnecessary sensitive customer credentials (PAN, Aadhaar, 16-digit cards)
PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
AADHAAR_RE = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
CARD_RE = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b")
SECRET_KV_RE = re.compile(r"\b(otp|pin|password|cvv)\s*(?:is|:|=)\s*\d{3,8}\b", re.I)

NUMERIC_TOKEN_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def redact_pii(text: str) -> str:
    """Redact obvious sensitive financial credentials before logging or sending to LLM."""
    t = CARD_RE.sub("[REDACTED_CARD]", text)
    t = AADHAAR_RE.sub("[REDACTED_AADHAAR]", t)
    t = PAN_RE.sub("[REDACTED_PAN]", t)
    t = SECRET_KV_RE.sub(r"\1 [REDACTED]", t)
    return t


def _normalize_num(tok: str) -> str:
    return tok.replace(",", "").strip()


def _extract_numeric_tokens(text: str) -> set[str]:
    return {_normalize_num(m.group(0)) for m in NUMERIC_TOKEN_RE.finditer(text)}


def _to_source_item(
    chunk: DocumentChunk,
    relevance_score: float | None = None,
) -> SourceItem:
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
        relevance_score=round(relevance_score, 3) if relevance_score is not None else None,
    )


def validate_and_hydrate(
    output: GeminiStructuredOutput,
    context_chunks: dict[str, DocumentChunk],
    relevance_scores: dict[str, float] | None = None,
    query_text: str = "",
) -> tuple[str, str, list[ClaimItem], list[SourceItem], bool]:
    """
    Validate LLM structured output against retrieved context chunks.
    Returns (status, answer, claims, sources, needs_repair).
    """
    if output.status == "not_found":
        msg = output.message or "I couldn't find information about that in the supplied FinBase knowledge base."
        return "not_found", msg, [], [], False

    if output.status == "clarification":
        msg = output.message or "Could you clarify which FinBase product or policy you are asking about?"
        return "clarification", msg, [], [], False

    valid_claims: list[ClaimItem] = []
    used_source_ids: list[str] = []
    had_invalid_citation = False

    for cl in output.claims:
        valid_ids = [eid for eid in cl.evidence_ids if eid in context_chunks]
        if not valid_ids:
            had_invalid_citation = True
            continue

        # Verify key numeric tokens (e.g., rates/fees/amounts) appear in cited evidence or user query
        cited_text = " ".join(context_chunks[eid].text for eid in valid_ids)
        cited_nums = _extract_numeric_tokens(cited_text)
        query_nums = _extract_numeric_tokens(query_text) if query_text else set()
        allowed_nums = cited_nums | query_nums
        claim_nums = _extract_numeric_tokens(cl.text)
        # Allow small structural numbers (1, 2, 3, 4, 5) or exact matches in evidence/query
        unmatched_nums = {
            n for n in claim_nums
            if n not in allowed_nums and ("%" in n or len(n.rstrip("%")) >= 2)
        }
        if unmatched_nums:
            # Check if any unmatched number is a simple arithmetic derivative or unit; flag if suspicious
            # Keep strict: if a percentage or large amount is not in cited evidence, mark for repair
            had_invalid_citation = True
            continue

        valid_claims.append(ClaimItem(text=cl.text.strip(), source_ids=valid_ids))
        for eid in valid_ids:
            if eid not in used_source_ids:
                used_source_ids.append(eid)

    if not valid_claims:
        if had_invalid_citation:
            return (
                "not_found",
                "I couldn't verify a grounded answer from the supplied FinBase knowledge base.",
                [],
                [],
                True,
            )
        msg = output.message or "I couldn't find information about that in the supplied FinBase knowledge base."
        return "not_found", msg, [], [], False

    status = "partial" if (output.status == "partial" or had_invalid_citation) else "answered"
    answer_text = " ".join(c.text for c in valid_claims)
    if output.message and status == "partial":
        answer_text = f"{answer_text}\n\nNote: {output.message}"

    scores = relevance_scores or {}
    sources = [
        _to_source_item(context_chunks[eid], relevance_score=scores.get(eid))
        for eid in used_source_ids
    ]
    return status, answer_text, valid_claims, sources, False
