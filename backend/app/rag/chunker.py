from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from transformers import AutoTokenizer

from app.rag.preprocess import StructuredElement


@dataclass
class DocumentChunk:
    chunk_id: str
    source_file: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    page_start: int
    page_end: int
    section: str | None
    subsection: str | None
    heading: str | None
    content_type: Literal["policy", "table", "faq"]
    faq_id: str | None
    policy_codes: list[str]
    parent_id: str
    evidence_group: str
    text: str
    raw_evidence: str
    spans: list[dict[str, Any]] = field(default_factory=list)
    token_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "document_title": self.document_title,
            "document_code": self.document_code,
            "effective_date": self.effective_date,
            "category": self.category,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "section": self.section,
            "subsection": self.subsection,
            "heading": self.heading,
            "content_type": self.content_type,
            "faq_id": self.faq_id,
            "policy_codes": self.policy_codes,
            "parent_id": self.parent_id,
            "evidence_group": self.evidence_group,
            "text": self.text,
            "raw_evidence": self.raw_evidence,
            "spans": self.spans,
            "token_count": self.token_count,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DocumentChunk:
        return cls(**d)


def _stable_hash(*parts: str, length: int = 16) -> str:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
    return h[:length]


def _faq_core_signature(text: str) -> str:
    """Normalize away per-item sequential IDs/clauses to group repeated FAQ templates."""
    s = re.sub(r"\bQ\d{3}\b", "QXXX", text)
    s = re.sub(r"\([^)]*(?:case|query|inquiry)\s+\d+\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\[Reference[^\]]+\]", "", s)
    s = re.sub(
        r"\b(?:WLTH-POL|WLTH-SEBI|WLT-CAT|PAY-SOP|PAY-REC|CC-RULE|CC-BILL|SAV-RULE|SAV-AUD|SAV-CAT|PL-REG|PL-VAL|SEC-POL|SEC-LOG|KYC-SEC-DIR)-\d+\b",
        "CODE",
        s,
    )
    s = re.sub(r"node\s+\d+", "node X", s)
    s = re.sub(r"loan tier code PL-\d+", "loan tier code PL-XX", s)
    s = re.sub(r"Risk Level \d+", "Risk Level X", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


class TokenAwareChunker:
    """Section-aware and format-aware chunker bounded by the embedding tokenizer limit."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        target_tokens: int = 190,
        overlap_tokens: int = 25,
        max_tokens: int = 240,
    ) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.target_tokens = target_tokens
        self.overlap_tokens = overlap_tokens
        self.max_tokens = max_tokens

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    def _split_text_by_tokens(self, text: str, prefix: str) -> list[str]:
        """Split text into token-bounded chunks with overlap, never exceeding max_tokens."""
        prefix_tokens = len(self.tokenizer.encode(prefix, add_special_tokens=False))
        budget = max(40, self.target_tokens - prefix_tokens)
        hard_budget = max(48, self.max_tokens - prefix_tokens - 4)  # 4 for [CLS]/[SEP] margin

        full_text = f"{prefix} {text}".strip() if prefix else text
        if self.count_tokens(full_text) <= self.max_tokens:
            return [full_text]

        # Split by lines/sentences first to preserve boundaries
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        chunks: list[str] = []
        current: list[str] = []

        for ln in lines:
            candidate_body = "\n".join(current + [ln])
            candidate = f"{prefix} {candidate_body}".strip() if prefix else candidate_body
            if self.count_tokens(candidate) <= budget:
                current.append(ln)
                continue

            if current:
                chunks.append(f"{prefix} " + "\n".join(current) if prefix else "\n".join(current))
                # Carry overlap from tail of current
                overlap_lines: list[str] = []
                for prev in reversed(current):
                    test_ov = "\n".join([prev] + overlap_lines)
                    if len(self.tokenizer.encode(test_ov, add_special_tokens=False)) <= self.overlap_tokens:
                        overlap_lines.insert(0, prev)
                    else:
                        break
                current = overlap_lines

            # If single line itself exceeds hard_budget, split by token IDs
            single_cand = f"{prefix} {ln}".strip() if prefix else ln
            if self.count_tokens(single_cand) > self.max_tokens:
                ids = self.tokenizer.encode(ln, add_special_tokens=False)
                step = max(20, hard_budget - self.overlap_tokens)
                for start in range(0, len(ids), step):
                    piece = self.tokenizer.decode(ids[start : start + hard_budget], skip_special_tokens=True).strip()
                    if piece:
                        chunks.append(f"{prefix} {piece}".strip() if prefix else piece)
                    if start + hard_budget >= len(ids):
                        break
                current = []
            else:
                current.append(ln)

        if current:
            chunks.append(f"{prefix} " + "\n".join(current) if prefix else "\n".join(current))

        return chunks

    def chunk_elements(self, elements: list[StructuredElement]) -> list[DocumentChunk]:
        """Produce section-aware, table-row-intact, FAQ-grouped DocumentChunks."""
        all_chunks: list[DocumentChunk] = []

        for el_idx, el in enumerate(elements):
            sec_label = el.subsection or el.section or ""
            hdr_label = el.heading or ""
            prefix = f"[{el.category} | {el.source_file}"
            if sec_label:
                prefix += f" | Sec {sec_label}"
            if hdr_label and el.content_type != "faq":
                prefix += f": {hdr_label}"
            prefix += "]"

            parent_id = _stable_hash(
                el.doc_sha256,
                str(el.page_start),
                str(el.page_end),
                sec_label,
                el.content_type,
                str(el_idx),
            )

            if el.content_type == "faq":
                sig = _faq_core_signature(el.text)
                evidence_group = _stable_hash("faq", el.source_file, sig)
            elif el.content_type == "table":
                evidence_group = _stable_hash("table", el.source_file, sec_label, hdr_label)
            else:
                evidence_group = parent_id

            pieces = self._split_text_by_tokens(el.text, prefix)
            for p_idx, piece in enumerate(pieces):
                tok_len = self.count_tokens(piece)
                if tok_len > self.max_tokens:
                    # Hard safety clamp (never silent truncation)
                    raise ValueError(
                        f"Chunk exceeded max_tokens ({tok_len} > {self.max_tokens}) in {el.source_file} p{el.page_start}"
                    )
                cid = _stable_hash(
                    el.doc_sha256,
                    f"{el.page_start}-{el.page_end}",
                    sec_label,
                    el.content_type,
                    str(el_idx),
                    str(p_idx),
                    piece,
                )
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=cid,
                        source_file=el.source_file,
                        document_title=el.document_title,
                        document_code=el.document_code,
                        effective_date=el.effective_date,
                        category=el.category,
                        page_start=el.page_start,
                        page_end=el.page_end,
                        section=el.section,
                        subsection=el.subsection,
                        heading=el.heading,
                        content_type=el.content_type,
                        faq_id=el.faq_id,
                        policy_codes=el.policy_codes,
                        parent_id=parent_id,
                        evidence_group=evidence_group,
                        text=piece,
                        raw_evidence=el.raw_evidence,
                        spans=el.spans,
                        token_count=tok_len,
                    )
                )

        # Deterministic ordering by chunk_id for index stability
        all_chunks.sort(key=lambda c: c.chunk_id)
        return all_chunks

    def chunk_recursive_baseline(
        self,
        elements: list[StructuredElement],
        chunk_chars: int = 700,
        overlap_chars: int = 100,
    ) -> list[DocumentChunk]:
        """700-char / 100-char recursive baseline for Gate 4 dev comparison."""
        all_chunks: list[DocumentChunk] = []
        for el_idx, el in enumerate(elements):
            sec_label = el.subsection or el.section or ""
            parent_id = _stable_hash("rec", el.doc_sha256, str(el_idx))
            text = el.text
            start = 0
            p_idx = 0
            while start < len(text):
                end = min(len(text), start + chunk_chars)
                piece = text[start:end].strip()
                # Ensure tokenizer cap
                while self.count_tokens(piece) > self.max_tokens and len(piece) > 50:
                    piece = piece[: int(len(piece) * 0.85)].strip()
                if piece:
                    tok_len = self.count_tokens(piece)
                    cid = _stable_hash("rec", el.doc_sha256, str(el_idx), str(p_idx), piece)
                    all_chunks.append(
                        DocumentChunk(
                            chunk_id=cid,
                            source_file=el.source_file,
                            document_title=el.document_title,
                            document_code=el.document_code,
                            effective_date=el.effective_date,
                            category=el.category,
                            page_start=el.page_start,
                            page_end=el.page_end,
                            section=el.section,
                            subsection=el.subsection,
                            heading=el.heading,
                            content_type=el.content_type,
                            faq_id=el.faq_id,
                            policy_codes=el.policy_codes,
                            parent_id=parent_id,
                            evidence_group=parent_id,
                            text=piece,
                            raw_evidence=el.raw_evidence,
                            spans=el.spans,
                            token_count=tok_len,
                        )
                    )
                    p_idx += 1
                if end >= len(text):
                    break
                start = max(start + 1, end - overlap_chars)

        all_chunks.sort(key=lambda c: c.chunk_id)
        return all_chunks
