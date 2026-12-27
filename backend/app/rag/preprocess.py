from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from app.rag.loader import ExtractedLine, ExtractedTable, LoadedDocument

SECTION_RE = re.compile(
    r"^Section\s+([A-Za-z0-9-]+)\s*:\s*(.+)$", re.IGNORECASE
)
SUBSECTION_RE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
FAQ_HEADER_RE = re.compile(r"^(Q\d{3})\s*:\s*(.+)$")
POLICY_CODE_RE = re.compile(
    r"\b(?:FB-[A-Z0-9-]+|WLTH-[A-Z0-9-]+|WLT-[A-Z0-9-]+|PAY-[A-Z0-9-]+|"
    r"CC-[A-Z0-9-]+|SAV-[A-Z0-9-]+|MET-PL-\d+|PL-[A-Z]+-\d+|"
    r"KYC-SEC-DIR-\d+|SEC-[A-Z]+-\d+|REG-\d+|U\d{2})\b"
)
MALFORMED_INR_RE = re.compile(r"₹\d+,\d{2},\d(?:\s|$|[+a-zA-Z])")


@dataclass
class StructuredElement:
    source_file: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    doc_sha256: str
    page_start: int
    page_end: int
    section: str | None
    subsection: str | None
    heading: str | None
    content_type: Literal["policy", "table", "faq"]
    faq_id: str | None
    policy_codes: list[str]
    text: str
    raw_evidence: str
    spans: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def clean_inline_text(text: str) -> str:
    """Clean safe formatting artifacts without altering financial numbers, units, or codes."""
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def _serialize_table(
    table: ExtractedTable,
    heading: str | None,
) -> tuple[str, str]:
    """Serialize a structured table preserving column headers and row relationships."""
    title_prefix = f"Table ({heading}): " if heading else "Table: "
    lines: list[str] = []
    raw_lines: list[str] = []
    headers = [clean_inline_text(h) for h in table.headers]

    for r_idx, row in enumerate(table.rows):
        cells = [clean_inline_text(c) for c in row]
        pairs = []
        for idx, val in enumerate(cells):
            if not val:
                continue
            hdr = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx+1}"
            pairs.append(f"{hdr}: {val}")
        if pairs:
            lines.append(title_prefix + " | ".join(pairs))
        raw_row = table.raw_rows[r_idx] if r_idx < len(table.raw_rows) else row
        raw_lines.append(" | ".join(str(x or "") for x in raw_row))

    return "\n".join(lines), "\n".join(raw_lines)


def _join_wrapped_lines(lines: list[ExtractedLine]) -> tuple[str, str]:
    """Join wrapped PDF lines into coherent paragraphs while preserving bullets and sub-items."""
    if not lines:
        return "", ""
    out_lines: list[str] = []
    raw_lines: list[str] = []
    buf = ""

    for ln in lines:
        txt = clean_inline_text(ln.text)
        raw_lines.append(ln.raw_text)
        if not txt:
            continue
        is_bullet = txt.startswith(("•", "-", "*", "1.", "2.", "3.", "4.", "5."))
        if is_bullet or SUBSECTION_RE.match(txt):
            if buf:
                out_lines.append(buf)
                buf = ""
            buf = txt
        else:
            if not buf:
                buf = txt
            elif buf.endswith((".", ":", "?", "!")) or len(buf) < 40 and txt[0].isupper():
                # Keep distinct short lines or sentence-ending lines separated cleanly if bullet
                if buf.startswith("•"):
                    buf = f"{buf} {txt}"
                else:
                    out_lines.append(buf)
                    buf = txt
            else:
                buf = f"{buf} {txt}"
    if buf:
        out_lines.append(buf)

    return "\n".join(out_lines), "\n".join(raw_lines)


def _extract_codes(text: str) -> list[str]:
    seen: list[str] = []
    for m in POLICY_CODE_RE.finditer(text):
        code = m.group(0)
        if code not in seen:
            seen.append(code)
    return seen


def preprocess_document(doc: LoadedDocument) -> tuple[list[StructuredElement], list[str]]:
    """Convert a LoadedDocument into clean StructuredElements (policy, table, faq)."""
    elements: list[StructuredElement] = []
    warnings: list[str] = list(doc.warnings)

    in_toc = False
    current_section: str | None = None
    current_subsection: str | None = None
    current_heading: str | None = None

    # Accumulators for current policy section or FAQ item
    policy_lines: list[ExtractedLine] = []
    faq_id: str | None = None
    faq_heading: str | None = None
    faq_lines: list[ExtractedLine] = []

    def flush_policy() -> None:
        nonlocal policy_lines
        if not policy_lines:
            return
        text, raw = _join_wrapped_lines(policy_lines)
        if not text.strip():
            policy_lines = []
            return
        for m in MALFORMED_INR_RE.finditer(text):
            warnings.append(
                f"{doc.source_file} p{policy_lines[0].page}: malformed INR grouping '{m.group(0).strip()}' preserved verbatim"
            )
        p_start = min(l.page for l in policy_lines)
        p_end = max(l.page for l in policy_lines)
        spans = [{"page": l.page, "bbox": list(round(v, 1) for v in l.bbox)} for l in policy_lines[:4]]
        elements.append(
            StructuredElement(
                source_file=doc.source_file,
                document_title=doc.document_title,
                document_code=doc.document_code,
                effective_date=doc.effective_date,
                category=doc.category,
                doc_sha256=doc.sha256,
                page_start=p_start,
                page_end=p_end,
                section=current_section,
                subsection=current_subsection,
                heading=current_heading,
                content_type="policy",
                faq_id=None,
                policy_codes=_extract_codes(text),
                text=text,
                raw_evidence=raw,
                spans=spans,
            )
        )
        policy_lines = []

    def flush_faq() -> None:
        nonlocal faq_id, faq_heading, faq_lines
        if not faq_id or not faq_lines:
            faq_id = None
            faq_heading = None
            faq_lines = []
            return
        text, raw = _join_wrapped_lines(faq_lines)
        p_start = min(l.page for l in faq_lines)
        p_end = max(l.page for l in faq_lines)
        spans = [{"page": l.page, "bbox": list(round(v, 1) for v in l.bbox)} for l in faq_lines[:4]]
        elements.append(
            StructuredElement(
                source_file=doc.source_file,
                document_title=doc.document_title,
                document_code=doc.document_code,
                effective_date=doc.effective_date,
                category=doc.category,
                doc_sha256=doc.sha256,
                page_start=p_start,
                page_end=p_end,
                section=current_section or "23",
                subsection=None,
                heading=faq_heading or current_heading,
                content_type="faq",
                faq_id=faq_id,
                policy_codes=_extract_codes(text),
                text=text,
                raw_evidence=raw,
                spans=spans,
            )
        )
        faq_id = None
        faq_heading = None
        faq_lines = []

    for page in doc.pages:
        # Interleave lines and tables in vertical reading order (top y0)
        items: list[tuple[float, str, ExtractedLine | ExtractedTable]] = []
        for ln in page.lines:
            items.append((ln.bbox[1], "line", ln))
        for tbl in page.tables:
            items.append((tbl.bbox[1], "table", tbl))
        items.sort(key=lambda x: x[0])

        for _, kind, obj in items:
            if kind == "table":
                tbl: ExtractedTable = obj  # type: ignore[assignment]
                flush_policy()
                flush_faq()
                t_text, t_raw = _serialize_table(tbl, current_heading)
                if t_text.strip():
                    for m in MALFORMED_INR_RE.finditer(t_text):
                        warnings.append(
                            f"{doc.source_file} p{tbl.page}: malformed INR grouping '{m.group(0).strip()}' in table preserved verbatim"
                        )
                    p_start = tbl.continued_from_page or tbl.page
                    elements.append(
                        StructuredElement(
                            source_file=doc.source_file,
                            document_title=doc.document_title,
                            document_code=doc.document_code,
                            effective_date=doc.effective_date,
                            category=doc.category,
                            doc_sha256=doc.sha256,
                            page_start=p_start,
                            page_end=tbl.page,
                            section=current_section,
                            subsection=current_subsection,
                            heading=current_heading,
                            content_type="table",
                            faq_id=None,
                            policy_codes=_extract_codes(t_text),
                            text=t_text,
                            raw_evidence=t_raw,
                            spans=[{"page": tbl.page, "bbox": [round(v, 1) for v in tbl.bbox]}],
                        )
                    )
                continue

            ln: ExtractedLine = obj  # type: ignore[assignment]
            clean_ln = clean_inline_text(ln.text)

            if clean_ln.lower() == "table of contents":
                in_toc = True
                continue

            # Detect Section heading
            sec_m = SECTION_RE.match(clean_ln)
            if sec_m and (ln.is_bold or ln.max_font_size >= 10.5):
                in_toc = False
                flush_policy()
                flush_faq()
                current_section = sec_m.group(1).strip()
                current_subsection = None
                current_heading = sec_m.group(2).strip()
                continue

            if in_toc:
                # Skip TOC link lines like "• [Section 1: ...](#section-1)"
                continue

            # Detect Subsection heading (e.g., 1.1 FinBase Neo Credit Card, 6.2 Foreclosure Charges & Rules)
            sub_m = SUBSECTION_RE.match(clean_ln)
            if sub_m and (ln.is_bold or ln.max_font_size >= 9.0) and not clean_ln.startswith("•"):
                flush_policy()
                flush_faq()
                current_subsection = sub_m.group(1).strip()
                current_heading = sub_m.group(2).strip()
                continue

            # Detect Section 6.1: style heading
            sec_sub_m = re.match(r"^Section\s+(\d+\.\d+)\s*:\s*(.+)$", clean_ln, re.IGNORECASE)
            if sec_sub_m and ln.is_bold:
                flush_policy()
                flush_faq()
                current_subsection = sec_sub_m.group(1).strip()
                current_heading = sec_sub_m.group(2).strip()
                continue

            # Detect FAQ item (Q001: ...)
            faq_m = FAQ_HEADER_RE.match(clean_ln)
            if faq_m:
                flush_policy()
                flush_faq()
                faq_id = faq_m.group(1)
                faq_heading = faq_m.group(2).strip()
                faq_lines = [ln]
                continue

            if faq_id is not None:
                faq_lines.append(ln)
            else:
                # Skip document front-matter metadata lines before Section 1
                if current_section is None and any(
                    clean_ln.startswith(p)
                    for p in ("Document Code:", "Effective Date:", "Issuing Authority:", "Classification:", doc.document_title)
                ):
                    continue
                policy_lines.append(ln)

    flush_policy()
    flush_faq()
    return elements, warnings
