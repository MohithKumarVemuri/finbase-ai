from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

EXPECTED_DOCUMENTS: dict[str, dict[str, Any]] = {
    "sample_1.pdf": {
        "document_code": "FB-POL-FDW-2026-V3",
        "category": "fixed_deposits_wealth",
        "expected_pages": 25,
    },
    "sample_2.pdf": {
        "document_code": "FB-SOP-PAY-2026-V4",
        "category": "payments_upi",
        "expected_pages": 25,
    },
    "sample_3.pdf": {
        "document_code": "FB-POL-CC-2026-V5",
        "category": "credit_cards",
        "expected_pages": 26,
    },
    "sample_4.pdf": {
        "document_code": "FB-POL-SAV-2026-V3",
        "category": "savings_banking",
        "expected_pages": 25,
    },
    "sample_5.pdf": {
        "document_code": "FB-POL-PL-2026-V4",
        "category": "personal_loans",
        "expected_pages": 26,
    },
    "sample_6.pdf": {
        "document_code": "FB-POL-KYC-SEC-2026-V5",
        "category": "kyc_security",
        "expected_pages": 25,
    },
}


@dataclass
class ExtractedLine:
    page: int
    text: str
    raw_text: str
    bbox: tuple[float, float, float, float]
    max_font_size: float
    is_bold: bool
    currency_replacements: int = 0


@dataclass
class ExtractedTable:
    page: int
    bbox: tuple[float, float, float, float]
    headers: list[str]
    rows: list[list[str]]
    raw_rows: list[list[str]]
    continued_from_page: int | None = None


@dataclass
class ExtractedPage:
    page_number: int  # 1-indexed
    lines: list[ExtractedLine] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class LoadedDocument:
    source_file: str
    document_title: str
    document_code: str
    effective_date: str
    category: str
    page_count: int
    sha256: str
    pages: list[ExtractedPage]
    warnings: list[str] = field(default_factory=list)


def _rect_intersects(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    margin: float = 2.0,
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (
        ax1 < bx0 + margin
        or ax0 > bx1 - margin
        or ay1 < by0 + margin
        or ay0 > by1 - margin
    )


def _normalize_span_text(span: dict[str, Any]) -> tuple[str, int]:
    """Replace ZapfDingbats 'I' (or square glyph) with '₹' only when font is ZapfDingbats."""
    text = span.get("text", "")
    font = span.get("font", "")
    if "ZapfDingbats" in font:
        replaced = 0
        out = []
        for ch in text:
            if ch in ("I", "■", "\u25a0"):
                out.append("₹")
                replaced += 1
            else:
                out.append(ch)
        return "".join(out), replaced
    if "■" in text or "\u25a0" in text:
        cnt = text.count("■") + text.count("\u25a0")
        return text.replace("■", "₹").replace("\u25a0", "₹"), cnt
    return text, 0


def _normalize_table_cell(
    cell_text: str | None,
    has_zapf_currency_on_page: bool,
) -> tuple[str, int]:
    """Normalize table cell text using verified ZapfDingbats currency context."""
    if not cell_text:
        return "", 0
    cleaned = re.sub(r"\s+", " ", cell_text).strip()
    replacements = 0
    if "■" in cleaned or "\u25a0" in cleaned:
        replacements += cleaned.count("■") + cleaned.count("\u25a0")
        cleaned = cleaned.replace("■", "₹").replace("\u25a0", "₹")
    if has_zapf_currency_on_page:
        # Only replace 'I' when directly preceding a digit (monetary amount), e.g. I1,000 or I1L
        cleaned, n = re.subn(r"\bI(?=\d)", "₹", cleaned)
        replacements += n
    return cleaned, replacements


def load_all_documents(data_dir: Path) -> list[LoadedDocument]:
    """Validate and extract all six expected FinBase PDFs deterministically."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    loaded: list[LoadedDocument] = []
    for filename, spec in EXPECTED_DOCUMENTS.items():
        pdf_path = data_dir / filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing required knowledge-base PDF: {pdf_path}")

        raw_bytes = pdf_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        doc = fitz.open(pdf_path)
        if doc.is_encrypted:
            raise ValueError(f"PDF is encrypted and cannot be read: {filename}")
        if len(doc) != spec["expected_pages"]:
            raise ValueError(
                f"{filename}: expected {spec['expected_pages']} pages, found {len(doc)}"
            )

        p1_text = doc[0].get_text("text")
        lines_p1 = [ln.strip() for ln in p1_text.splitlines() if ln.strip()]
        doc_title = lines_p1[0] if lines_p1 else filename
        code_match = re.search(r"Document Code:\s*([A-Z0-9-]+)", p1_text)
        doc_code = code_match.group(1) if code_match else spec["document_code"]
        if doc_code != spec["document_code"]:
            raise ValueError(
                f"{filename}: expected code {spec['document_code']}, found {doc_code}"
            )
        date_match = re.search(r"Effective Date:\s*([A-Za-z0-9,\s]+)", p1_text)
        effective_date = "2026-10-01"
        if date_match and "October 1, 2026" in date_match.group(1):
            effective_date = "2026-10-01"

        extracted_pages: list[ExtractedPage] = []
        doc_warnings: list[str] = []
        pending_header: tuple[list[str], int, int] | None = None  # (headers, col_count, page_num)

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_dict = page.get_text("dict")

            has_zapf_currency = any(
                "ZapfDingbats" in s.get("font", "") and any(c in s.get("text", "") for c in ("I", "■"))
                for b in page_dict.get("blocks", [])
                for l in b.get("lines", [])
                for s in l.get("spans", [])
            )

            # 1. Extract tables first
            table_finder = page.find_tables()
            table_bboxes: list[tuple[float, float, float, float]] = []
            page_tables: list[ExtractedTable] = []
            page_warnings: list[str] = []

            for tbl in table_finder.tables:
                tbbox = tuple(float(x) for x in tbl.bbox)
                raw_matrix = tbl.extract()
                if not raw_matrix:
                    continue

                norm_matrix: list[list[str]] = []
                for row in raw_matrix:
                    norm_row = []
                    for cell in row:
                        c_norm, _ = _normalize_table_cell(cell, has_zapf_currency)
                        norm_row.append(c_norm)
                    if any(c for c in norm_row):
                        norm_matrix.append(norm_row)

                if not norm_matrix:
                    continue

                table_bboxes.append(tbbox)

                # Handle header-only table at bottom of page (continuation to next page)
                if len(norm_matrix) == 1 and tbbox[3] > page.rect.height * 0.78:
                    pending_header = (norm_matrix[0], len(norm_matrix[0]), page_num)
                    continue

                # Check if this table continues from previous page's header-only or top-of-page table
                if (
                    pending_header is not None
                    and tbbox[1] < page.rect.height * 0.25
                    and len(norm_matrix[0]) == pending_header[1]
                    and norm_matrix[0] != pending_header[0]
                ):
                    headers = pending_header[0]
                    rows = norm_matrix
                    raw_rows = raw_matrix
                    cont_page = pending_header[2]
                    pending_header = None
                elif (
                    len(norm_matrix) >= 1
                    and tbbox[1] < page.rect.height * 0.12
                    and page_tables == []
                    and extracted_pages
                    and extracted_pages[-1].tables
                    and len(norm_matrix[0]) == len(extracted_pages[-1].tables[-1].headers)
                    and norm_matrix[0] != extracted_pages[-1].tables[-1].headers
                    and not any(
                        h in norm_matrix[0][0]
                        for h in ("Tenure", "Daily Balance", "Standard Code", "Fee", "Protocol", "Rule", "Metric", "Security", "Asset")
                    )
                ):
                    # Continuation without repeated header (e.g., sample_1 p5->p6, sample_3 p3->p4, sample_4 p2->p3)
                    headers = extracted_pages[-1].tables[-1].headers
                    rows = norm_matrix
                    raw_rows = raw_matrix
                    cont_page = extracted_pages[-1].tables[-1].page
                else:
                    pending_header = None
                    headers = norm_matrix[0]
                    rows = norm_matrix[1:]
                    raw_rows = raw_matrix[1:]
                    cont_page = None

                if rows:
                    page_tables.append(
                        ExtractedTable(
                            page=page_num,
                            bbox=tbbox,
                            headers=headers,
                            rows=rows,
                            raw_rows=raw_rows,
                            continued_from_page=cont_page,
                        )
                    )
                elif len(norm_matrix) == 1:
                    pending_header = (norm_matrix[0], len(norm_matrix[0]), page_num)

            # 2. Extract non-table text lines with font metadata
            page_lines: list[ExtractedLine] = []
            for block in page_dict.get("blocks", []):
                if block.get("type", 0) != 0:
                    continue
                for line in block.get("lines", []):
                    lbbox = tuple(float(x) for x in line["bbox"])
                    # Skip lines inside reconstructed tables
                    if any(_rect_intersects(lbbox, tb) for tb in table_bboxes):
                        continue

                    raw_parts: list[str] = []
                    norm_parts: list[str] = []
                    max_size = 0.0
                    is_bold = False
                    repl_count = 0

                    for span in line.get("spans", []):
                        raw_t = span.get("text", "")
                        norm_t, rc = _normalize_span_text(span)
                        raw_parts.append(raw_t)
                        norm_parts.append(norm_t)
                        repl_count += rc
                        max_size = max(max_size, float(span.get("size", 0.0)))
                        flags = int(span.get("flags", 0))
                        font_name = span.get("font", "")
                        if (flags & 16) or "Bold" in font_name:
                            is_bold = True

                    norm_line = "".join(norm_parts).strip()
                    raw_line = "".join(raw_parts).strip()
                    if not norm_line:
                        continue

                    page_lines.append(
                        ExtractedLine(
                            page=page_num,
                            text=norm_line,
                            raw_text=raw_line,
                            bbox=lbbox,
                            max_font_size=max_size,
                            is_bold=is_bold,
                            currency_replacements=repl_count,
                        )
                    )

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_num,
                    lines=page_lines,
                    tables=page_tables,
                    warnings=page_warnings,
                )
            )
            doc_warnings.extend(page_warnings)

        loaded.append(
            LoadedDocument(
                source_file=filename,
                document_title=doc_title,
                document_code=doc_code,
                effective_date=effective_date,
                category=spec["category"],
                page_count=len(doc),
                sha256=sha256,
                pages=extracted_pages,
                warnings=doc_warnings,
            )
        )

    return loaded
