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
from src.rag_engine import (
    DEFAULT_MODEL,
    build_context,
    estimate_token_count,
    generate_answer,
    judge_rag_answer,
)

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
    run_judge: bool = True,
    model_name: str = DEFAULT_MODEL,
):
    precisions, recalls, hits, mrrs, ndcgs, latencies, ctx_tokens = [], [], [], [], [], [], []
    citation_rates = []
    judge_correctness, judge_completeness, judge_faithfulness, judge_citation_acc, judge_supported = (
        [],
        [],
        [],
        [],
        [],
    )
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
            log_item["model_used"] = gen.get("model_name", model_name)
            log_item["answer"] = gen["answer"]
            log_item["citation_check"] = cit_stats
            if gen["llm_called"] and cit_stats["total_citations"] > 0:
                citation_rates.append(cit_stats["citation_grounding_rate"])

            if gen["llm_called"] and run_judge:
                judge_res = judge_rag_answer(
                    case["question"],
                    results,
                    gen["answer"],
                    model_name=model_name,
                )
                log_item["llm_judge"] = judge_res
                if judge_res:
                    judge_correctness.append(float(judge_res.get("correctness", 0)))
                    judge_completeness.append(float(judge_res.get("completeness", 0)))
                    judge_faithfulness.append(float(judge_res.get("faithfulness", 0)))
                    judge_citation_acc.append(float(judge_res.get("citation_correctness", 0)))
                    judge_supported.append(1.0 if judge_res.get("all_citations_supported") else 0.0)
            print(
                f"  [{strategy}] {case['id']} | llm_called={gen['llm_called']} | "
                f"model={gen.get('model_name')} | cit_grounding={cit_stats['citation_grounding_rate']}"
            )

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
    if eval_llm and judge_correctness:
        summary["LLM_Judge"] = {
            "Avg_Correctness_5": round(float(np.mean(judge_correctness)), 2),
            "Avg_Completeness_5": round(float(np.mean(judge_completeness)), 2),
            "Avg_Faithfulness_5": round(float(np.mean(judge_faithfulness)), 2),
            "Avg_Citation_Correctness_5": round(float(np.mean(judge_citation_acc)), 2),
            "All_Citations_Supported_Rate": round(float(np.mean(judge_supported)), 4),
        }

    return summary, per_case_logs


def build_qualitative_highlights(all_logs: dict[str, list[dict]]) -> dict:
    """Chọn tự động 3 trường hợp tiêu biểu: tốt nhất, thất bại/thấp nhất, khác biệt lớn nhất giữa các chiến lược."""
    primary_key = "recursive" if "recursive" in all_logs else next(iter(all_logs))
    primary_logs = all_logs[primary_key]

    best_case = max(primary_logs, key=lambda x: (x["P@3"] + x["R@3"], x["MRR"]))
    worst_case = min(primary_logs, key=lambda x: (x["Hit@3"], x["MRR"], x["P@3"]))

    strategies = list(all_logs.keys())
    diff_entry = {}
    if len(strategies) >= 2:
        best_spread = -1.0
        for idx in range(len(primary_logs)):
            mrr_vals = [all_logs[s][idx]["MRR"] for s in strategies]
            p_vals = [all_logs[s][idx]["P@3"] for s in strategies]
            spread = (max(mrr_vals) - min(mrr_vals)) + (max(p_vals) - min(p_vals))
            if spread > best_spread:
                best_spread = spread
                diff_entry = {
                    "id": primary_logs[idx]["id"],
                    "question": primary_logs[idx]["question"],
                    **{
                        s: {
                            "P@3": all_logs[s][idx]["P@3"],
                            "R@3": all_logs[s][idx]["R@3"],
                            "MRR": all_logs[s][idx]["MRR"],
                        }
                        for s in strategies
                    },
                }

    return {
        f"best_case_{primary_key}": {
            "id": best_case["id"],
            "question": best_case["question"],
            "P@3": best_case["P@3"],
            "R@3": best_case["R@3"],
            "MRR": best_case["MRR"],
            "retrieved": best_case["retrieved"],
        },
        f"weakest_or_failure_case_{primary_key}": {
            "id": worst_case["id"],
            "question": worst_case["question"],
            "P@3": worst_case["P@3"],
            "R@3": worst_case["R@3"],
            "MRR": worst_case["MRR"],
            "retrieved": worst_case["retrieved"],
        },
        "largest_strategy_difference": diff_entry,
    }


def write_markdown_report(comparison: dict, output_path: Path):
    """Tạo báo cáo đánh giá Markdown tổng hợp đáp ứng mục 3.3, 3.4 và 6.3."""
    lines = [
        "# Báo cáo Đánh giá Hệ thống Hybrid RAG (Trợ lý Nghiên cứu Đa Tài Liệu)",
        "",
        "## 1. Cấu hình Retrieval & Chunking",
        "- **Phương án Retrieval (Mục 3.3)**: Hybrid Search — kết hợp Semantic Search (`FAISS IndexFlatIP`, cosine similarity) và Keyword Search (`BM25Okapi`) trên cùng tập chunk và cùng hệ thống `chunk_id`.",
        f"- **Embedding Model**: `{EMBED_MODEL_NAME}`",
        "- **Reciprocal Rank Fusion (RRF)**: `BM25 Top-8` + `FAISS Top-8` → RRF (`rrf_k=60`) → chọn `Top-3` (eval) / `Top-5` (UI).",
        "- **Chiến lược Chunking**: `recursive` (chiến lược chính được chọn, `chunk_size=800`, `overlap=120`) đối chiếu với `fixed` (baseline theo mục 6.3).",
        "",
        "## 2. Kết quả định lượng theo Chiến lược Chunking (Hybrid Search, K=3)",
        "| Chiến lược | Tổng Chunks | Độ dài TB | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 | Latency (ms) | Context Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for strat, s in comparison["chunking_summaries"].items():
        lines.append(
            f"| `{strat}` | {s['total_chunks']} | {s['avg_chunk_len']} | {s['Precision@3']} | "
            f"{s['Recall@3']} | {s['Hit@3']} | {s['MRR']} | {s['nDCG@3']} | {s['Avg_Latency_ms']} | {s['Avg_Context_Tokens_Est']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Lý do chọn Hybrid Search (Đối chiếu BM25 vs FAISS vs Hybrid RRF trên Recursive)",
            "| Phương pháp | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 | Latency (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mode, s in comparison["retrieval_mode_summaries"].items():
        lines.append(
            f"| `{mode}` | {s['Precision@3']} | {s['Recall@3']} | {s['Hit@3']} | {s['MRR']} | {s['nDCG@3']} | {s['Avg_Latency_ms']} |"
        )

    has_llm = any("LLM_Judge" in s for s in comparison["chunking_summaries"].values())
    if has_llm:
        lines.extend(
            [
                "",
                "## 4. Đánh giá Chất lượng Câu trả lời & Citation Correctness (LLM Judge)",
                "| Chiến lược | Grounding Rate | Correctness (/5) | Completeness (/5) | Faithfulness (/5) | Citation Correctness (/5) | All Citations Supported |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for strat, s in comparison["chunking_summaries"].items():
            j = s.get("LLM_Judge", {})
            lines.append(
                f"| `{strat}` | {s.get('Avg_Citation_Grounding_Rate', 'N/A')} | "
                f"{j.get('Avg_Correctness_5', 'N/A')} | {j.get('Avg_Completeness_5', 'N/A')} | "
                f"{j.get('Avg_Faithfulness_5', 'N/A')} | {j.get('Avg_Citation_Correctness_5', 'N/A')} | "
                f"{j.get('All_Citations_Supported_Rate', 'N/A')} |"
            )

    hl = comparison["qualitative_highlights"]
    lines.extend(
        [
            "",
            "## 5. Phân tích 03 trường hợp tiêu biểu",
            "```json",
            json.dumps(hl, indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    )
    output_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá hệ thống Hybrid RAG theo đề tài")
    parser.add_argument("--eval-llm", action="store_true", help="Sinh câu trả lời LLM và chấm điểm Citation Correctness")
    parser.add_argument("--skip-judge", action="store_true", help="Bỏ qua bước LLM Judge để tiết kiệm quota API (vẫn đo Citation Grounding)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Tên model Gemini sử dụng khi --eval-llm")
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["recursive", "fixed"],
        choices=["recursive", "fixed"],
        help="Danh sách chiến lược chunking cần đánh giá (chính + baseline)",
    )
    parser.add_argument(
        "--llm-strategies",
        nargs="+",
        default=["recursive"],
        choices=["recursive", "fixed"],
        help="Chỉ chạy --eval-llm trên các chiến lược này để tiết kiệm quota Free Tier (mặc định: recursive)",
    )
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

    for strat in args.strategies:
        chunks = build_chunks(
            pages,
            strategy=strat,
            chunk_size=800,
            overlap=120,
        )
        retriever = HybridRetriever(chunks, model_name=EMBED_MODEL_NAME, embedder=embedder)
        if strat == "recursive":
            rec_retriever = retriever
            rec_chunks = chunks

        run_llm_for_strat = args.eval_llm and (strat in args.llm_strategies)
        summary, logs = evaluate_retriever_on_cases(
            retriever,
            chunks,
            test_cases,
            strategy=strat,
            mode="hybrid",
            k=3,
            eval_llm=run_llm_for_strat,
            run_judge=not args.skip_judge,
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

    retrieval_modes_summary = {}
    if rec_retriever is not None:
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

    highlights = build_qualitative_highlights(all_logs)
    comparison = {
        "chunking_summaries": all_summaries,
        "retrieval_mode_summaries": retrieval_modes_summary,
        "qualitative_highlights": highlights,
    }
    Path("eval/comparison_summary.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown_report(comparison, Path("eval/evaluation_report.md"))
    print("\n=== 3 TRƯỜNG HỢP PHÂN TÍCH ĐỊNH TÍNH ===")
    print(json.dumps(highlights, indent=2, ensure_ascii=False))
