# Dataset Audit & Data Quality Report

## Source Corpus Inventory

| File | Pages | Document Code | Category | Extracted FAQs | SHA-256 (prefix) |
|---|---:|---|---|---:|---|
| `sample_1.pdf` | 25 | `FB-POL-FDW-2026-V3` | `fixed_deposits_wealth` | 100 | `24211b095e120204` |
| `sample_2.pdf` | 25 | `FB-SOP-PAY-2026-V4` | `payments_upi` | 100 | `5c7b04d0a40a8a00` |
| `sample_3.pdf` | 26 | `FB-POL-CC-2026-V5` | `credit_cards` | 100 | `2667daba441d92ad` |
| `sample_4.pdf` | 25 | `FB-POL-SAV-2026-V3` | `savings_banking` | 100 | `4ad45e092ff07035` |
| `sample_5.pdf` | 26 | `FB-POL-PL-2026-V4` | `personal_loans` | 100 | `aad9ebca565916ce` |
| `sample_6.pdf` | 25 | `FB-POL-KYC-SEC-2026-V5` | `kyc_security` | 100 | `37b060e471de72c6` |
| **Total** | **152** | — | **6 categories** | **600** | — |

## Observed Extraction Hazards & Mitigations

1. **ZapfDingbats Currency Glyph (`I` / `■` → `₹`)**:
   - In PyMuPDF span extraction, the rupee symbol is encoded using the `ZapfDingbats` font as the character `I` (or `■` in Poppler).
   - **Mitigation**: `loader.py` inspects `span["font"]` and converts `I`/`■` to `₹` **only** when the span uses `ZapfDingbats` (or in table cells on pages verified to use `ZapfDingbats` currency spans, matching `I(?=\d)`). Genuine English words starting with `I` are untouched.
2. **Malformed Numerals Preserved Verbatim**:
   - `sample_4.pdf` tables (e.g., `SAV-OPS-403` on p.2–8) contain `₹5,00,0` and `sample_5.pdf` p.9 (`Loan Cancellation / Reversal Fee`) contains `₹1,00,0 + Interest accrued during cooling days`.
   - **Mitigation**: Logged as extraction warnings (18 warnings) and preserved verbatim without guessing.
3. **Multi-Page Tables & Header Inheritance**:
   - `sample_4.pdf` p.2 ends with a header-only table (`Standard Code | Service Type | ...`) whose rows appear on p.3; `sample_1.pdf` p.5→6 and `sample_3.pdf` p.3→4 continue tables across page breaks.
   - **Mitigation**: `loader.py` detects bottom-of-page header-only tables and top-of-page continuations, inheriting column headers and tracking `page_start`–`page_end`.
4. **Repeated FAQ Templates vs. Primary Policy Sections**:
   - Each PDF has 100 FAQs (`Q001`–`Q100`) repeating core answers with different sequential codes, and some FAQs cite outdated section numbers (e.g., `sample_5.pdf` Q001 cites Section 4.2 while actual foreclosure policy is Section 6.2 on p.3 and fee schedule is Section 21 on p.9).
   - **Mitigation**: Equivalent FAQ cores share an `evidence_group` hash to prevent duplicate crowding, while primary `policy` and `table` chunks receive an RRF preference boost and evidence-link expansion.
5. **TOC Filtering**:
   - Table of Contents blocks are skipped during preprocessing so TOC-only links are never indexed as authoritative policy.
