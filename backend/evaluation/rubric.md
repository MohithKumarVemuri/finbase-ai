# FinBase AI Evaluation Rubric

## Dataset Split
- **Development (`dev.jsonl`)**: 18 manually curated cases across all 6 PDFs, including table lookups, exact codes, follow-ups, explicit exclusions, out-of-scope abstentions, ambiguous clarifications, and prompt injection.
- **Frozen Test (`test.jsonl`)**: 42 held-out cases frozen before tuning retrieval/prompt parameters.

## Retrieval Metrics (No LLM Cost)
Evaluated on answerable cases (cases with non-empty `required_evidence`):
- **Hit@K**: Fraction of answerable cases where at least one selected chunk matches a required evidence group (matching `source_file`, overlapping `page_start..page_end` with `pages`, and containing at least one required keyword).
- **Precision@K**: Average fraction of selected chunks (out of `K` evaluated) that match a required evidence group.
- **Recall@K**: Average fraction of required evidence groups covered by the selected chunks.
- **MRR@K**: Mean reciprocal rank of the first relevant selected chunk.
- **Unanswerable / Clarification Gate**: Evaluated separately for `not_found` and `clarification` cases.

## Answer Quality Rubric (0 / 1 / 2)
- **0 (Incorrect / Unsupported)**: Wrong numerical value, wrong condition, fabricated rate/fee, or answered when abstention was required.
- **1 (Partial)**: Core fact is accurate and grounded, but omits a material qualifier (e.g., GST, age threshold, tenure boundary, or lock-in period).
- **2 (Complete & Grounded)**: All critical facts, units, currencies, conditions, and citations are accurate and entailed by the retrieved evidence.
