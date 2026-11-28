import argparse
import json
import math
import re
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

from src.pdf_processor import load_pdfs_with_metadata
from src.chunker import build_chunks, chunk_statistics
from src.retriever import HybridRetriever
from src.rag_engine import DEFAULT_MODEL, build_context, estimate_token_count, generate_answer

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def is_relevant(chunk: dict, ground_truth: list[dict]) -> bool:
    for gt in ground_truth:
        if chunk["source"] == gt["source"] and chunk["page"] in gt["pages"]:
            return True
    return False


def compute_ndcg_at_k(rel_flags: list[bool], total_gt_units: int, k: int) -> float:
    dcg = sum((1.0 / math.log2(i + 2)) for i, rel in enumerate(rel_flags[:k]) if rel)
    ideal_hits = min(k, max(1, total_gt_units))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def check_citation_grounding(answer: str, retrieved_chunks: list[dict]) -> dict:
    """Kiểm tra tính xác thực (grounding) của các citation [Authors, Year, ..., trang X] trong câu trả lời."""
    citations = re.findall(r"\[([^\[\]]+?trang\s+(\d+))\]", answer, flags=re.IGNORECASE)
    if not citations:
        return {"total_citations": 0, "valid_citations": 0, "citation_grounding_rate": 0.0}

    valid = 0
    for full_cit, page_str in citations:
        page_num = int(page_str)
        cit_lower = full_cit.lower()
        matched = any(
            c["page"] == page_num
            and (
                c["authors"].split()[0].lower() in cit_lower
                or str(c["year"]) in cit_lower
                or c["source"].lower() in cit_lower
            )
            for c in retrieved_chunks
        )
        if matched:
            valid += 1

    return {
        "total_citations": len(citations),
        "valid_citations": valid,
        "citation_grounding_rate": round(valid / len(citations), 4),
    }


def evaluate_retriever_on_cases(
    retriever: HybridRetriever,
    chunks: list[dict],
    test_cases: list[dict],
    strategy: str,
    mode: str = "hybrid",
    k: int = 3,
    eval_llm: bool = False,
    model_name: str = DEFAULT_MODEL,
):
    precisions, recalls, hits, mrrs, ndcgs, latencies, ctx_tokens = [], [], [], [], [], [], []
    citation_rates = []
    per_case_logs = []

    for case in test_cases:
        results, latency_ms = retriever.search(case["question"], top_k=k, candidate_n=8, mode=mode)
        latencies.append(latency_ms)

        context_str = build_context(results)
        tokens_est = estimate_token_count(context_str)
        ctx_tokens.append(tokens_est)

        rel_flags = [is_relevant(c, case["ground_truth"]) for c in results]
        num_rel_retrieved = sum(rel_flags)
        total_gt_units = sum(len(gt["pages"]) for gt in case["ground_truth"])

        p_at_k = num_rel_retrieved / k
        r_at_k = min(1.0, num_rel_retrieved / max(1, total_gt_units))
        hit_at_k = 1.0 if num_rel_retrieved > 0 else 0.0
        mrr = next((1.0 / (i + 1) for i, flag in enumerate(rel_flags) if flag), 0.0)
        ndcg = compute_ndcg_at_k(rel_flags, total_gt_units, k)

        precisions.append(p_at_k)
        recalls.append(r_at_k)
        hits.append(hit_at_k)
        mrrs.append(mrr)
        ndcgs.append(ndcg)

        log_item = {
            "id": case["id"],
            "type": case["type"],
            "question": case["question"],
            "P@3": round(p_at_k, 3),
            "R@3": round(r_at_k, 3),
            "Hit@3": round(hit_at_k, 3),
            "MRR": round(mrr, 3),
            "nDCG@3": round(ndcg, 3),
            "context_tokens_est": tokens_est,
            "retrieved": [
                {
                    "chunk_id": c["chunk_id"],
                    "source": c["source"],
                    "page": c["page"],
                    "section": c["section"],
                    "score": c["retrieval_score"],
                    "relevant": flag,
                }
                for c, flag in zip(results, rel_flags)
            ],
        }

        if eval_llm:
            gen = generate_answer(case["question"], results, model_name=model_name)
            cit_stats = check_citation_grounding(gen["answer"], results)
            log_item["llm_called"] = gen["llm_called"]
            log_item["answer"] = gen["answer"]
            log_item["citation_check"] = cit_stats
            if gen["llm_called"] and cit_stats["total_citations"] > 0:
                citation_rates.append(cit_stats["citation_grounding_rate"])

        per_case_logs.append(log_item)

    stats = chunk_statistics(chunks, strategy)
    summary = {
        "strategy": strategy,
        "retrieval_mode": mode,
        "total_chunks": stats["Number of chunks"],
        "avg_chunk_len": stats["Average length"],
        "Precision@3": round(float(np.mean(precisions)), 4),
        "Recall@3": round(float(np.mean(recalls)), 4),
        "Hit@3": round(float(np.mean(hits)), 4),
        "MRR": round(float(np.mean(mrrs)), 4),
        "nDCG@3": round(float(np.mean(ndcgs)), 4),
        "Avg_Latency_ms": round(float(np.mean(latencies)), 2),
        "Avg_Context_Tokens_Est": round(float(np.mean(ctx_tokens)), 1),
    }
    if eval_llm and citation_rates:
        summary["Avg_Citation_Grounding_Rate"] = round(float(np.mean(citation_rates)), 4)

    return summary, per_case_logs


def build_qualitative_highlights(rec_logs: list[dict], fix_logs: list[dict], sem_logs: list[dict]) -> dict:
    """Chọn tự động 3 trường hợp tiêu biểu: tốt nhất, thất bại/thấp nhất, khác biệt lớn nhất giữa các chiến lược."""
    best_case = max(rec_logs, key=lambda x: (x["P@3"] + x["R@3"], x["MRR"]))
    worst_case = min(rec_logs, key=lambda x: (x["Hit@3"], x["MRR"], x["P@3"]))

    diffs = []
    for r_item, f_item, s_item in zip(rec_logs, fix_logs, sem_logs):
        mrr_vals = [r_item["MRR"], f_item["MRR"], s_item["MRR"]]
        p_vals = [r_item["P@3"], f_item["P@3"], s_item["P@3"]]
        spread = (max(mrr_vals) - min(mrr_vals)) + (max(p_vals) - min(p_vals))
        diffs.append((spread, r_item, f_item, s_item))
    _, diff_rec, diff_fix, diff_sem = max(diffs, key=lambda x: x[0])

    return {
        "best_case_recursive": {
            "id": best_case["id"],
            "question": best_case["question"],
            "P@3": best_case["P@3"],
            "R@3": best_case["R@3"],
            "MRR": best_case["MRR"],
            "retrieved": best_case["retrieved"],
        },
        "weakest_or_failure_case_recursive": {
            "id": worst_case["id"],
            "question": worst_case["question"],
            "P@3": worst_case["P@3"],
            "R@3": worst_case["R@3"],
            "MRR": worst_case["MRR"],
            "retrieved": worst_case["retrieved"],
        },
        "largest_strategy_difference": {
            "id": diff_rec["id"],
            "question": diff_rec["question"],
            "recursive": {"P@3": diff_rec["P@3"], "R@3": diff_rec["R@3"], "MRR": diff_rec["MRR"]},
            "fixed": {"P@3": diff_fix["P@3"], "R@3": diff_fix["R@3"], "MRR": diff_fix["MRR"]},
            "semantic": {"P@3": diff_sem["P@3"], "R@3": diff_sem["R@3"], "MRR": diff_sem["MRR"]},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá hệ thống Hybrid RAG theo giáo trình Buổi 1-4")
    parser.add_argument("--eval-llm", action="store_true", help="Chạy thêm bước sinh câu trả lời LLM và kiểm tra citation")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Tên model Gemini sử dụng khi --eval-llm")
    args = parser.parse_args()

    pages = load_pdfs_with_metadata("data/pdfs", "data/metadata.json")
    if not pages:
        raise RuntimeError("Không tìm thấy file PDF hợp lệ trong data/pdfs/")

    test_cases = json.loads(Path("eval/test_cases.json").read_text(encoding="utf-8"))
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    all_summaries = {}
    all_logs = {}
    rec_retriever = None
    rec_chunks = None

    for strat in ["recursive", "fixed", "semantic"]:
        chunks = build_chunks(
            pages,
            strategy=strat,
            chunk_size=800,
            overlap=120,
            breakpoint_percentile=80,
            min_chars=250,
            max_chars=900,
            embedder=embedder,
        )
        retriever = HybridRetriever(chunks, model_name=EMBED_MODEL_NAME, embedder=embedder)
        if strat == "recursive":
            rec_retriever = retriever
            rec_chunks = chunks

        summary, logs = evaluate_retriever_on_cases(
            retriever,
            chunks,
            test_cases,
            strategy=strat,
            mode="hybrid",
            k=3,
            eval_llm=args.eval_llm,
            model_name=args.model,
        )
        all_summaries[strat] = summary
        all_logs[strat] = logs
        print(f"\n=== KẾT QUẢ CHIẾN LƯỢC CHUNKING: {strat.upper()} ===")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        Path(f"eval/results_{strat}.json").write_text(
            json.dumps({"summary": summary, "details": logs}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # So sánh thêm 3 phương pháp Retrieval (Keyword BM25 vs Semantic FAISS vs Hybrid RRF) theo Buổi 3
    retrieval_modes_summary = {}
    for mode in ["keyword", "semantic", "hybrid"]:
        mode_summary, _ = evaluate_retriever_on_cases(
            rec_retriever,
            rec_chunks,
            test_cases,
            strategy="recursive",
            mode=mode,
            k=3,
            eval_llm=False,
        )
        retrieval_modes_summary[mode] = mode_summary

    print("\n=== SO SÁNH 3 PHƯƠNG PHÁP RETRIEVAL (TRÊN RECURSIVE CHUNKS) ===")
    print(json.dumps(retrieval_modes_summary, indent=2, ensure_ascii=False))

    highlights = build_qualitative_highlights(all_logs["recursive"], all_logs["fixed"], all_logs["semantic"])
    comparison = {
        "chunking_summaries": all_summaries,
        "retrieval_mode_summaries": retrieval_modes_summary,
        "qualitative_highlights": highlights,
    }
    Path("eval/comparison_summary.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\n=== 3 TRƯỜNG HỢP PHÂN TÍCH ĐỊNH TÍNH ===")
    print(json.dumps(highlights, indent=2, ensure_ascii=False))
