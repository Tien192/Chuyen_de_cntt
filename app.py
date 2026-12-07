import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import streamlit as st

from src.pdf_processor import load_pdfs_with_metadata
from src.chunker import build_chunks, chunk_statistics
from src.retriever import HybridRetriever
from src.rag_engine import (
    AGENT_PROFILES,
    DEFAULT_MODEL,
    build_context,
    evaluate_chunking_comparison,
    generate_answer,
    generate_no_rag_answer,
    list_available_models,
    resolve_gemini_api_key,
)

PDF_DIR = Path("data/pdfs")
META_PATH = Path("data/metadata.json")
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
PRIMARY_STRATEGY = "recursive"

PDF_DIR.mkdir(parents=True, exist_ok=True)
if not META_PATH.exists():
    META_PATH.write_text("{}", encoding="utf-8")

st.set_page_config(page_title="Trợ lý nghiên cứu đa tài liệu", layout="wide")
st.title("Trợ lý nghiên cứu đa tài liệu (Hybrid RAG)")

st.session_state.setdefault("notebook", [])
st.session_state.setdefault("last_result", None)
st.session_state.setdefault("retrieval_compare", None)
st.session_state.setdefault("chunk_stats_rows", None)
st.session_state.setdefault("chunk_compare", None)


@st.cache_resource
def get_embedder():
    return SentenceTransformer(EMBED_MODEL_NAME)


@st.cache_resource
def init_pipeline(strategy: str = PRIMARY_STRATEGY):
    pages = load_pdfs_with_metadata(str(PDF_DIR), str(META_PATH))
    if not pages:
        return None, [], []
    embedder = get_embedder()
    chunks = build_chunks(
        pages,
        strategy=strategy,
        chunk_size=800,
        overlap=120,
    )
    retriever = HybridRetriever(chunks, model_name=EMBED_MODEL_NAME, embedder=embedder)
    sources = sorted({c["source"] for c in chunks})
    return retriever, sources, chunks


@st.cache_data(ttl="10m")
def get_gemini_models(has_key_token: str) -> list[str]:
    return list_available_models(resolve_gemini_api_key(st.session_state.get("gemini_api_key_input")))


# --- Sidebar: Cấu hình & Upload tài liệu ---
with st.sidebar:
    st.header("Cấu hình hệ thống")
    top_k = st.slider(
        "Số chunk đưa vào context (Top-K)",
        min_value=3,
        max_value=8,
        value=5,
        help="Khuyến nghị Top-3 hoặc Top-5 theo cấu hình Hybrid Search (BM25 Top-8 + FAISS Top-8 → RRF).",
        key="top_k_slider",
    )

    with st.expander("Thông số Pipeline", expanded=False):
        st.caption(
            "• Chiến lược Chunking: **Recursive Chunking** (`chunk_size=800`, `overlap=120`)\n\n"
            "• Phương án Retrieval: **Hybrid Search** (BM25 Top-8 + FAISS Top-8 → RRF `k=60`)\n\n"
            "• Embedding: `paraphrase-multilingual-MiniLM-L12-v2`\n\n"
            "• Vector Index: `FAISS IndexFlatIP` (Cosine Similarity)\n\n"
            f"• Top-K Context: `{top_k}` chunk (cùng `chunk_id` giữa BM25 & FAISS)"
        )

    api_key_input = st.text_input(
        "Gemini API key (tùy chọn)",
        type="password",
        placeholder="Để trống nếu đã cấu hình trong secrets/code",
        key="gemini_api_key_input",
    )

    active_key = resolve_gemini_api_key(api_key_input)
    model_options = get_gemini_models(str(hash(active_key)))
    default_idx = model_options.index(DEFAULT_MODEL) if DEFAULT_MODEL in model_options else 0
    selected_model = st.selectbox(
        "Model Gemini",
        options=model_options,
        index=default_idx,
        key="gemini_model_select",
    )

    selected_agent = st.selectbox(
        "Chế độ Agent",
        options=list(AGENT_PROFILES.keys()),
        index=0,
        key="agent_profile_select",
    )

    st.divider()
    st.header("Upload tài liệu PDF mới")
    uploaded = st.file_uploader("Chọn file PDF", type=["pdf"], key="pdf_uploader")
    if uploaded:
        with st.form("upload_meta_form"):
            title = st.text_input("Tiêu đề tài liệu", value=uploaded.name.replace(".pdf", ""))
            authors = st.text_input("Tác giả (vd: Zhou et al.)", value="Unknown")
            year = st.text_input("Năm công bố", value="2024")
            venue = st.text_input("Hội nghị / Tạp chí", value="arXiv")
            document_type = st.selectbox(
                "Loại tài liệu",
                options=["Paper", "Report", "Technical note"],
                index=0,
            )
            doi_url = st.text_input("DOI / URL", value="https://arxiv.org/")
            submitted = st.form_submit_button("Lưu & cập nhật index", width="stretch")

        if submitted:
            (PDF_DIR / uploaded.name).write_bytes(uploaded.getvalue())
            meta = json.loads(META_PATH.read_text(encoding="utf-8"))
            meta[uploaded.name] = {
                "title": title,
                "authors": authors,
                "year": year,
                "venue": venue,
                "document_type": document_type,
                "doi_url": doi_url,
            }
            META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            st.cache_resource.clear()
            st.session_state["chunk_stats_rows"] = None
            st.success(f"Đã thêm {uploaded.name}!", icon=":material/check_circle:")
            st.rerun()

retriever, all_sources, active_chunks = init_pipeline(PRIMARY_STRATEGY)

if not retriever:
    st.warning(
        "Chưa có file PDF nào trong `data/pdfs/`. Hãy upload ít nhất 03 tài liệu ở thanh bên trái.",
        icon=":material/warning:",
    )
    st.stop()

selected_sources = st.multiselect(
    "Chọn phạm vi tài liệu truy vấn (để trống = toàn bộ corpus):",
    options=all_sources,
    default=[],
    key="selected_sources",
)

tab_qa, tab_retrieval, tab_chunking = st.tabs(
    [
        "Hỏi đáp & Nghiên cứu (Hybrid RAG)",
        "So sánh Retrieval (BM25 / FAISS / Hybrid)",
        "Đối chiếu Chunking (Recursive vs Baseline)",
    ]
)

# =====================================================================
# TAB 1: HỎI ĐÁP & NGHIÊN CỨU ĐA TÀI LIỆU
# =====================================================================
with tab_qa:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        query = st.text_input(
            "Câu hỏi nghiên cứu",
            placeholder="Nhập câu hỏi về khái niệm, phương pháp, kết quả hoặc so sánh nhiều tài liệu...",
            key="query_input",
        )
        run_search = st.button(
            "Tìm kiếm & tổng hợp",
            type="primary",
            icon=":material/search:",
            key="search_btn",
        )

    compare_norag = st.toggle(
        "So sánh thêm câu trả lời Không RAG (No-RAG baseline)",
        value=False,
        key="compare_norag_toggle",
    )

    if run_search:
        if not query.strip():
            st.warning("Vui lòng nhập câu hỏi trước khi tìm kiếm.", icon=":material/info:")
        else:
            with st.spinner(f"Đang truy xuất Hybrid Search (BM25 + FAISS + RRF) và tổng hợp với {selected_model}..."):
                chunks, latency_ms = retriever.search(
                    query=query.strip(),
                    top_k=top_k,
                    candidate_n=8,
                    selected_sources=selected_sources if selected_sources else None,
                    mode="hybrid",
                )
                result = generate_answer(
                    query.strip(),
                    chunks,
                    model_name=selected_model,
                    api_key=api_key_input or None,
                    agent_profile=selected_agent,
                )
                no_rag_res = (
                    generate_no_rag_answer(
                        query.strip(),
                        model_name=selected_model,
                        api_key=api_key_input or None,
                    )
                    if compare_norag
                    else None
                )
            st.session_state["last_result"] = {
                "query": query.strip(),
                "result": result,
                "no_rag": no_rag_res,
                "latency_ms": latency_ms,
                "strategy": PRIMARY_STRATEGY,
                "retrieval_mode": "hybrid",
            }

    last_item = st.session_state.get("last_result")
    if last_item:
        result = last_item["result"]
        latency_ms = last_item["latency_ms"]

        if last_item.get("no_rag"):
            col_rag, col_norag = st.columns(2)
            with col_rag:
                with st.container(border=True):
                    st.subheader("Câu trả lời có RAG (Bám nguồn)")
                    st.markdown(result["answer"])
            with col_norag:
                with st.container(border=True):
                    st.subheader("Câu trả lời Không RAG (LLM thuần)")
                    st.markdown(last_item["no_rag"]["answer"])
        else:
            st.subheader("Câu trả lời")
            st.markdown(result["answer"])

        st.caption(
            f"Chunking: `{last_item.get('strategy', PRIMARY_STRATEGY)}` | "
            f"Retrieval: `{last_item.get('retrieval_mode', 'hybrid')}` | "
            f"Model: `{result.get('model_name', selected_model)}` | "
            f"Agent: {result.get('agent_profile', selected_agent)} | "
            f"Latency: {latency_ms:.1f} ms | "
            f"Context: ~{result['context_tokens_est']} tokens ({result['context_words']} từ)"
        )

        if st.button("Lưu vào research notebook", icon=":material/bookmark_add:", key="save_notebook_btn"):
            st.session_state.notebook.append({"query": last_item["query"], "answer": result["answer"]})
            st.toast("Đã lưu vào Notebook!", icon=":material/bookmark_added:")

        st.subheader("Danh sách tài liệu đã sử dụng")
        unique_refs = []
        seen = set()
        for c in result["sources_used"]:
            key = (c["source"], c["page"], c["section"])
            if key not in seen:
                seen.add(key)
                unique_refs.append(
                    {
                        "Loại": c["document_type"],
                        "Tiêu đề": c["title"],
                        "Tác giả": c["authors"],
                        "Năm": c["year"],
                        "Section / Trang": f"{c['section']} (Trang {c['page']})",
                        "DOI / URL": c["doi_url"],
                        "RRF Score": c["rrf_score"],
                    }
                )
        st.dataframe(
            unique_refs,
            width="stretch",
            hide_index=True,
            column_config={"DOI / URL": st.column_config.LinkColumn("DOI / URL")},
            alt="Bảng danh sách tài liệu học thuật đã được sử dụng trong câu trả lời",
        )

        with st.expander("Xem chi tiết các chunk đã truy xuất (Metadata & Text)"):
            for rank, c in enumerate(result["sources_used"], 1):
                st.markdown(
                    f"**Top {rank}** | `chunk_id={c['chunk_id']}` | `strategy={c['strategy']}` | "
                    f"`{c['source']}` (Trang {c['page']}, {c['section']}) | Score: `{c['rrf_score']}`"
                )
                st.text(c["text"])

    if st.session_state.notebook:
        st.divider()
        st.subheader("Research notebook cá nhân")
        md_export = ""
        for idx, note in enumerate(st.session_state.notebook, 1):
            with st.expander(f"Ghi chú #{idx}: {note['query']}"):
                st.markdown(note["answer"])
            md_export += f"## {idx}. {note['query']}\n\n{note['answer']}\n\n---\n\n"
        st.download_button(
            "Tải xuống notebook (.md)",
            data=md_export,
            file_name="research_notebook.md",
            icon=":material/download:",
            key="download_notebook_btn",
        )

# =====================================================================
# TAB 2: SO SÁNH RETRIEVAL (MINH CHỨNG LÝ DO CHỌN HYBRID SEARCH)
# =====================================================================
with tab_retrieval:
    st.caption(
        "Đối chiếu trực tiếp kết quả Top-K giữa Keyword Search (BM25), Semantic Search (FAISS) "
        "và Hybrid Search (RRF, k=60) trên cùng tập chunk Recursive và `chunk_id`."
    )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        ret_query = st.text_input(
            "Truy vấn kiểm thử Retrieval",
            placeholder="Ví dụ: Quy định rank r và alpha trong LoRA hoặc UniNER-7B",
            key="ret_compare_query",
        )
        run_ret_compare = st.button(
            "So sánh 3 phương pháp Retrieval",
            type="primary",
            icon=":material/compare_arrows:",
            key="ret_compare_btn",
        )

    if run_ret_compare and ret_query.strip():
        comp = retriever.compare_search_modes(
            query=ret_query.strip(),
            top_k=min(top_k, 5),
            candidate_n=8,
            selected_sources=selected_sources if selected_sources else None,
        )
        st.session_state["retrieval_compare"] = {"query": ret_query.strip(), "data": comp}

    ret_comp = st.session_state.get("retrieval_compare")
    if ret_comp:
        comp_data = ret_comp["data"]
        rows = []
        for mode_label, mode_key in [
            ("Keyword (BM25)", "keyword"),
            ("Semantic (FAISS)", "semantic"),
            ("Hybrid (RRF)", "hybrid"),
        ]:
            res_list, lat = comp_data[mode_key]
            for rank, c in enumerate(res_list, 1):
                rows.append(
                    {
                        "Phương pháp": mode_label,
                        "Rank": rank,
                        "Chunk ID": c["chunk_id"],
                        "Tài liệu": c["source"],
                        "Trang": c["page"],
                        "Section": c["section"],
                        "Score": c["retrieval_score"],
                        "Latency (ms)": round(lat, 2),
                        "Trích đoạn": c["text"][:220].replace("\n", " ") + "...",
                    }
                )
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            alt="Bảng so sánh Top-K giữa Keyword BM25, Semantic FAISS và Hybrid RRF",
        )

# =====================================================================
# TAB 3: ĐỐI CHIẾU CHIẾN LƯỢC CHÍNH (RECURSIVE) VS BASELINE (FIXED-SIZE)
# =====================================================================
with tab_chunking:
    st.caption(
        "Chiến lược chính được chọn cho project là **Recursive Chunking** (`chunk_size=800`, `overlap=120`), "
        "đối chiếu với baseline **Fixed-size Chunking** theo yêu cầu mục 6.3."
    )

    if st.button("Tính thống kê Recursive (chính) vs Fixed-size (baseline)", icon=":material/analytics:", key="calc_stats_btn"):
        with st.spinner("Đang thống kê tập chunks Recursive và Fixed-size..."):
            _, _, rec_c = init_pipeline("recursive")
            _, _, fix_c = init_pipeline("fixed")
            st.session_state["chunk_stats_rows"] = [
                chunk_statistics(rec_c, "Recursive (Chính)"),
                chunk_statistics(fix_c, "Fixed-size (Baseline)"),
            ]

    if st.session_state.get("chunk_stats_rows"):
        st.dataframe(
            st.session_state["chunk_stats_rows"],
            width="stretch",
            hide_index=True,
            alt="Bảng thống kê độ dài và số lượng chunk giữa Recursive và Fixed-size",
        )

    st.divider()
    with st.container(horizontal=True, vertical_alignment="bottom"):
        chunk_query = st.text_input(
            "Câu hỏi kiểm thử Recursive vs Fixed-size",
            placeholder="Nhập cùng một câu hỏi để chạy Hybrid RAG trên Recursive và Fixed-size",
            key="chunk_compare_query",
        )
        run_chunk_compare = st.button(
            "Chạy so sánh Recursive vs Baseline",
            type="primary",
            icon=":material/science:",
            key="chunk_compare_btn",
        )

    run_ai_judge = st.checkbox(
        "Gọi Gemini AI nhận xét so sánh 2 chiến lược (tốn thêm 1 lượt API)",
        value=False,
        key="chunk_ai_judge_checkbox",
    )

    if run_chunk_compare and chunk_query.strip():
        q_clean = chunk_query.strip()
        src_filter = selected_sources if selected_sources else None
        with st.spinner("Đang chạy Hybrid RAG trên Recursive và Fixed-size..."):
            r_rec, _, _ = init_pipeline("recursive")
            r_fix, _, _ = init_pipeline("fixed")

            bundles = {}
            for key_name, ret in [("recursive", r_rec), ("fixed", r_fix)]:
                c_list, lat = ret.search(q_clean, top_k=min(top_k, 3), candidate_n=8, selected_sources=src_filter)
                ans = generate_answer(
                    q_clean,
                    c_list,
                    model_name=selected_model,
                    api_key=api_key_input or None,
                    agent_profile=selected_agent,
                )
                bundles[key_name] = {
                    "chunks": c_list,
                    "latency_ms": lat,
                    "context": build_context(c_list),
                    "answer": ans["answer"],
                    "tokens_est": ans["context_tokens_est"],
                }

            ai_eval_text = (
                evaluate_chunking_comparison(
                    q_clean,
                    bundles,
                    model_name=selected_model,
                    api_key=api_key_input or None,
                )
                if run_ai_judge
                else None
            )
            st.session_state["chunk_compare"] = {
                "query": q_clean,
                "bundles": bundles,
                "ai_eval": ai_eval_text,
            }

    c_comp = st.session_state.get("chunk_compare")
    if c_comp:
        bundles = c_comp["bundles"]
        cols = st.columns(2)
        for col, (label, k_name) in zip(
            cols,
            [("1. Recursive (Chiến lược chính)", "recursive"), ("2. Fixed-size (Baseline)", "fixed")],
        ):
            b = bundles[k_name]
            with col:
                with st.container(border=True):
                    st.subheader(label)
                    st.caption(f"Latency: {b['latency_ms']:.1f} ms | ~{b['tokens_est']} tokens")
                    st.markdown(b["answer"])
                    with st.expander("Context đã truy xuất"):
                        for idx_c, ch in enumerate(b["chunks"], 1):
                            st.markdown(
                                f"**#{idx_c}** `{ch['source']}` (tr.{ch['page']}, id={ch['chunk_id']}, "
                                f"score={ch['rrf_score']})"
                            )
                            st.text(ch["text"][:350])

        if c_comp.get("ai_eval"):
            st.subheader("Nhận xét so sánh của AI")
            st.markdown(c_comp["ai_eval"])
