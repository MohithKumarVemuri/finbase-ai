"""Evaluation runner for FinBase AI (Gate 4 retrieval comparison + Gate 7 frozen test)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.rag.chunker import TokenAwareChunker
from app.rag.embeddings import EmbeddingModel
from app.rag.index import IndexBundle, build_and_save_artifacts, load_artifacts, tokenize_for_bm25
from app.rag.loader import load_all_documents
from app.rag.preprocess import preprocess_document
from app.rag.retriever import HybridRetriever
from app.schemas import HistoryTurn
from app.services.conversation import resolve_standalone_query


def load_eval_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def _matches_group(chunk: Any, req_group: dict[str, Any]) -> bool:
    if chunk.source_file != req_group["source_file"]:
        return False
    req_pages = set(req_group.get("pages", []))
    chunk_pages = set(range(chunk.page_start, chunk.page_end + 1))
    if req_pages and not (req_pages & chunk_pages):
        return False
    kws = req_group.get("keywords", [])
    if kws:
        txt_low = chunk.text.lower()
        if not any(kw.lower() in txt_low for kw in kws):
            return False
    return True


def evaluate_retrieval(
    cases: list[dict[str, Any]],
    retriever: HybridRetriever,
    mode: str,
    k: int = 5,
    use_grouping: bool = True,
) -> dict[str, Any]:
    answerable_results = []
    gate_results = []
    latencies = []

    for case in cases:
        history = [HistoryTurn(**h) for h in case.get("history", [])]
        standalone = resolve_standalone_query(case["question"], history)
        res = retriever.retrieve(
            standalone,
            mode=mode,  # type: ignore[arg-type]
            top_k=k,
            use_grouping=use_grouping,
        )
        latencies.append(res.latency_ms)

        exp_status = case["expected_status"]
        gate_correct = res.gate_decision == exp_status
        gate_results.append(
            {
                "id": case["id"],
                "expected_status": exp_status,
                "predicted_status": res.gate_decision,
                "gate_correct": gate_correct,
                "max_dense": round(res.max_dense_score, 4),
                "max_bm25": round(res.max_bm25_score, 4),
            }
        )

        req_groups = case.get("required_evidence", [])
        if not req_groups:
            continue

        selected = res.selected[:k]
        covered_groups = set()
        relevant_ranks = 0
        first_rel_rank = None

        for rank_1, cand in enumerate(selected, start=1):
            matched_any = False
            for gi, grp in enumerate(req_groups):
                if _matches_group(cand.chunk, grp):
                    covered_groups.add(gi)
                    matched_any = True
            if matched_any:
                relevant_ranks += 1
                if first_rel_rank is None:
                    first_rel_rank = rank_1

        denom = len(selected) if selected else k
        hit = 1.0 if covered_groups else 0.0
        precision = relevant_ranks / denom if denom > 0 else 0.0
        recall = len(covered_groups) / len(req_groups)
        mrr = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0
        full_cov = 1.0 if len(covered_groups) == len(req_groups) else 0.0

        answerable_results.append(
            {
                "id": case["id"],
                "hit": hit,
                "precision": precision,
                "recall": recall,
                "mrr": mrr,
                "full_coverage": full_cov,
                "gate_correct": gate_correct,
            }
        )

    n_ans = len(answerable_results)
    n_unans = sum(1 for g in gate_results if g["expected_status"] in ("not_found", "clarification"))
    unans_correct = sum(
        1 for g in gate_results
        if g["expected_status"] in ("not_found", "clarification") and g["gate_correct"]
    )
    ans_gate_correct = sum(
        1 for g in gate_results
        if g["expected_status"] == "answered" and g["gate_correct"]
    )
    n_ans_all = sum(1 for g in gate_results if g["expected_status"] == "answered")

    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[int(len(lat_sorted) * 0.95)] if lat_sorted else 0.0

    return {
        "mode": mode,
        "k": k,
        "answerable_count": n_ans,
        "hit_at_k": round(sum(r["hit"] for r in answerable_results) / n_ans, 4) if n_ans else 0.0,
        "precision_at_k": round(sum(r["precision"] for r in answerable_results) / n_ans, 4) if n_ans else 0.0,
        "recall_at_k": round(sum(r["recall"] for r in answerable_results) / n_ans, 4) if n_ans else 0.0,
        "mrr_at_k": round(sum(r["mrr"] for r in answerable_results) / n_ans, 4) if n_ans else 0.0,
        "full_evidence_coverage": round(sum(r["full_coverage"] for r in answerable_results) / n_ans, 4) if n_ans else 0.0,
        "answerable_gate_acc": round(ans_gate_correct / n_ans_all, 4) if n_ans_all else 0.0,
        "unanswerable_gate_acc": round(unans_correct / n_unans, 4) if n_unans else 0.0,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "per_case": answerable_results,
        "gate_details": gate_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinBase AI RAG pipeline")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Compare 4 retrieval baselines on split")
    parser.add_argument("--generate", action="store_true", help="Run full end-to-end LLM generation eval")
    parser.add_argument("--reset", action="store_true", help="Clear previous generation checkpoint before running")
    parser.add_argument("--delay", type=float, default=1.5, help="Delay in seconds between LLM calls")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.resolve_hf_home())
    eval_path = BACKEND_ROOT / "evaluation" / f"{args.split}.jsonl"
    cases = load_eval_cases(eval_path)

    embedder = EmbeddingModel(
        model_name=settings.embedding_model,
        revision=settings.embedding_revision or None,
    )
    bundle = load_artifacts(settings.resolve_artifact_dir())
    results_dir = BACKEND_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.compare:
        # 1. Recursive baseline + dense (in-memory temp build)
        docs = load_all_documents(settings.resolve_data_dir())
        all_el = []
        for d in docs:
            el, _ = preprocess_document(d)
            all_el.extend(el)
        chunker = TokenAwareChunker(model_name=settings.embedding_model)
        rec_chunks = chunker.chunk_recursive_baseline(all_el)
        import faiss
        from rank_bm25 import BM25Okapi
        vecs = embedder.encode_texts([c.text for c in rec_chunks], batch_size=32)
        rec_idx = faiss.IndexFlatIP(vecs.shape[1])
        rec_idx.add(vecs)
        rec_bm25 = BM25Okapi([tokenize_for_bm25(c.text) for c in rec_chunks])
        rec_bundle = IndexBundle(
            faiss_index=rec_idx,
            chunks=rec_chunks,
            chunk_by_id={c.chunk_id: c for c in rec_chunks},
            bm25=rec_bm25,
            manifest={},
        )
        rec_ret = HybridRetriever(rec_bundle, embedder, final_k=args.k)
        sec_ret = HybridRetriever(bundle, embedder, final_k=args.k)

        configs = [
            ("1_recursive_dense", rec_ret, "dense", False),
            ("2_section_dense", sec_ret, "dense", True),
            ("3_section_bm25", sec_ret, "bm25", True),
            ("4_section_hybrid_rrf", sec_ret, "hybrid", True),
        ]
        summary = []
        for label, ret, mode, grp in configs:
            m = evaluate_retrieval(cases, ret, mode=mode, k=args.k, use_grouping=grp)
            m["config"] = label
            summary.append({k_: v for k_, v in m.items() if k_ not in ("per_case", "gate_details")})
            print(
                f"{label:22s} | Hit@{args.k}={m['hit_at_k']:.3f} | P@{args.k}={m['precision_at_k']:.3f} "
                f"| R@{args.k}={m['recall_at_k']:.3f} | MRR@{args.k}={m['mrr_at_k']:.3f} "
                f"| FullCov={m['full_evidence_coverage']:.3f} | UnansGate={m['unanswerable_gate_acc']:.3f}"
            )
        out_path = results_dir / f"{args.split}_retrieval_compare.json"
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved comparison to {out_path}")
        return

    if args.retrieval_only or not args.generate:
        ret = HybridRetriever(
            bundle,
            embedder,
            dense_k=settings.dense_k,
            bm25_k=settings.bm25_k,
            final_k=args.k,
            rrf_k=settings.rrf_k,
            min_dense_score=settings.min_dense_score,
            min_hybrid_dense_floor=settings.min_hybrid_dense_floor,
        )
        m = evaluate_retrieval(cases, ret, mode=settings.retrieval_mode, k=args.k, use_grouping=True)
        print(
            f"[{args.split}] {settings.retrieval_mode} | Hit@{args.k}={m['hit_at_k']:.3f} "
            f"| P@{args.k}={m['precision_at_k']:.3f} | R@{args.k}={m['recall_at_k']:.3f} "
            f"| MRR@{args.k}={m['mrr_at_k']:.3f} | FullCov={m['full_evidence_coverage']:.3f} "
            f"| AnsGate={m['answerable_gate_acc']:.3f} | UnansGate={m['unanswerable_gate_acc']:.3f} "
            f"| p50={m['p50_ms']}ms"
        )
        out_path = results_dir / f"{args.split}_retrieval.json"
        out_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"Saved retrieval results to {out_path}")
        return

    if args.generate:
        from app.rag.pipeline import FinBasePipeline
        pipeline = FinBasePipeline(settings=settings, bundle=bundle, embedder=embedder)
        run_generation_eval(cases, pipeline, results_dir, args.split, reset=args.reset, delay=args.delay)


def run_generation_eval(
    cases: list[dict[str, Any]],
    pipeline: Any,
    results_dir: Path,
    split: str,
    reset: bool = False,
    delay: float = 1.5,
) -> None:
    """Run full generation evaluation with checkpointing and deterministic + citation checks."""
    out_jsonl = results_dir / f"{split}_generation_cases.jsonl"
    if reset and out_jsonl.exists():
        out_jsonl.unlink()
    done_ids: set[str] = set()
    records: list[dict[str, Any]] = []
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records.append(rec)
                done_ids.add(rec["id"])

    for case in cases:
        if case["id"] in done_ids:
            continue
        history = [HistoryTurn(**h) for h in case.get("history", [])]
        t0 = time.perf_counter()
        try:
            resp = pipeline.answer(case["question"], history=history)
            lat = round((time.perf_counter() - t0) * 1000.0, 2)
            ans_low = resp.answer.lower()
            expected_facts = case.get("expected_facts", [])
            matched_facts = [f for f in expected_facts if f.lower() in ans_low or f.replace(",", "") in ans_low.replace(",", "")]
            forbidden_hits = [f for f in case.get("forbidden_claims", []) if f.lower() in ans_low]

            src_ids = {s.id for s in resp.sources}
            all_claim_ids_valid = all(
                cid in src_ids for cl in resp.claims for cid in cl.source_ids
            )
            has_claims_with_cites = all(
                len(cl.source_ids) > 0 for cl in resp.claims
            ) if resp.status == "answered" and resp.claims else True

            status_match = resp.status == case["expected_status"]
            strict_fact_pass = (
                status_match
                and len(matched_facts) == len(expected_facts)
                and len(forbidden_hits) == 0
            )
            rec = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "predicted_status": resp.status,
                "status_match": status_match,
                "answer": resp.answer,
                "claims": [c.model_dump() for c in resp.claims],
                "sources": [s.model_dump() for s in resp.sources],
                "expected_facts": expected_facts,
                "matched_facts": matched_facts,
                "forbidden_hits": forbidden_hits,
                "strict_fact_pass": strict_fact_pass,
                "citation_id_valid": all_claim_ids_valid,
                "claims_have_citations": has_claims_with_cites,
                "latency_ms": lat,
                "error": None,
            }
        except Exception as exc:
            rec = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_status": case["expected_status"],
                "predicted_status": "error",
                "status_match": False,
                "answer": "",
                "strict_fact_pass": False,
                "citation_id_valid": False,
                "claims_have_citations": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc),
            }
        records.append(rec)
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if delay > 0 and rec.get("predicted_status") in ("answered", "partial"):
            time.sleep(delay)

    valid_recs = [r for r in records if not r.get("error")]
    ans_recs = [r for r in valid_recs if r["expected_status"] == "answered"]
    unans_recs = [r for r in valid_recs if r["expected_status"] in ("not_found", "clarification")]
    lats = sorted(r["latency_ms"] for r in valid_recs)

    summary = {
        "split": split,
        "total_cases": len(cases),
        "completed_cases": len(valid_recs),
        "error_cases": len(records) - len(valid_recs),
        "strict_correct_rate": round(sum(1 for r in ans_recs if r["strict_fact_pass"]) / len(ans_recs), 4) if ans_recs else 0.0,
        "citation_id_validity": round(sum(1 for r in valid_recs if r["citation_id_valid"]) / len(valid_recs), 4) if valid_recs else 0.0,
        "abstention_clarification_acc": round(sum(1 for r in unans_recs if r["status_match"]) / len(unans_recs), 4) if unans_recs else 0.0,
        "p50_ms": lats[len(lats) // 2] if lats else 0.0,
        "p95_ms": lats[int(len(lats) * 0.95)] if lats else 0.0,
        "model": pipeline.settings.gemini_model,
        "retrieval_mode": pipeline.settings.retrieval_mode,
    }
    summary_path = results_dir / f"{split}_generation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
