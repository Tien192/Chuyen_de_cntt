# Phân Tích Chi Tiết Mã Nguồn & Thuật Toán Theo Cấu Trúc Báo Cáo

**Dự án:** Hệ thống Trợ lý Nghiên cứu Đa Tài Liệu sử dụng Kiến trúc Hybrid RAG (`BM25 + FAISS + RRF`)

---

## 1. Tổng Quan Kiến Trúc Mã Nguồn & Luồng Phụ Thuộc

Mã nguồn dự án được tổ chức theo mô hình phân tầng rõ ràng, tách biệt hoàn toàn giữa xử lý dữ liệu (`src/`), giao diện tương tác (`app.py`) và kiểm thử đánh giá (`eval/`):

```text
data/pdfs/*.pdf + data/metadata.json
        │
        ▼
[src/pdf_processor.py]  ──► Đọc từng trang PDF, làm sạch text, nhận diện Section, gán metadata
        │
        ▼
[src/chunker.py]        ──► Phân mảnh Recursive (chính) / Fixed-size (baseline), gán chunk_id 0..N-1
        │
        ▼
[src/retriever.py]      ──► Xây dựng FAISS IndexFlatIP + BM25Okapi trên cùng chunk_id, hợp nhất RRF
        │
        ▼
[src/rag_engine.py]     ──► Đóng gói Context, SYSTEM_PROMPT + Agent, gọi Gemini API (Fallback Pool)
        │
        ├──► [app.py]           (Giao diện Streamlit 3 Tab, Upload PDF, Research Notebook)
        └──► [eval/evaluate.py] (Đánh giá Retrieval, Citation Grounding, LLM Judge & Báo cáo)
```

---

## 2. Phân Tích Module Thu Thập & Tiền Xử Lý PDF (`src/pdf_processor.py`)

### 2.1. Làm sạch văn bản trích xuất (`clean_pdf_text`, dòng 48–58)
Khi dùng PyMuPDF (`pymupdf`) trích xuất văn bản từ các bài báo LaTeX (ICLR, NeurIPS, arXiv), văn bản thô thường mắc 3 lỗi phổ biến gây nhiễu cho cả BM25 và mô hình embedding. Hàm `clean_pdf_text()` xử lý tuần tự qua 4 bước:
1. **Chuẩn hóa ký tự Ligature** (dòng 7–13, 50–51): Bảng ánh xạ `_LIGATURES` thay thế các ký tự ghép Unicode (`ﬁ` → `fi`, `ﬂ` → `fl`, `ﬀ` → `ff`, `ﬃ` → `ffi`, `ﬄ` → `ffl`). Nếu không thay thế, từ `"fine-tuning"` bị trích xuất thành `"ﬁne-tuning"`, khiến BM25 không thể khớp với truy vấn chứa `"fine-tuning"`.
2. **Nối từ bị ngắt dòng qua dấu gạch nối** (dòng 53): Biểu thức `re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)` nối lại các từ bị tách ở cuối dòng (ví dụ `"trans-\nformer"` → `"transformer"`).
3. **Chuẩn hóa dấu xuống dòng và khoảng trắng** (dòng 55–57): Gộp từ 3 dấu xuống dòng liên tiếp trở lên thành `\n\n` (giữ ranh giới đoạn văn cho `Recursive Chunking`), đồng thời nén khoảng trắng/tab thừa trên cùng một dòng thành 1 dấu cách.

### 2.2. Thuật toán nhận diện tiêu đề mục (`_is_section_heading` & `detect_section`, dòng 61–99)
Bài toán khó khi đọc bài báo PDF là phân biệt **tiêu đề section** với **dòng số liệu trong bảng** (ví dụ `"86.69 AnatEM"` hoặc `"2 Learning Rate"`). Thuật toán giải quyết qua 2 lớp lọc:
1. **Lọc loại trừ nhiễu (`_is_section_heading`, dòng 61–83):**
   - Loại bỏ dòng rỗng, dòng dài hơn `80` ký tự, dòng header hội nghị (`"published as a conference paper..."`), hoặc dòng kết thúc bằng dấu câu (`.`, `,`, `;`) vì đó là câu văn xuôi.
   - Loại bỏ dòng chứa ký hiệu `%` hoặc chứa từ `3` cụm số trở lên (dòng bảng kết quả thực nghiệm).
   - Giới hạn mẫu đánh số mục `_SECTION_NUM_PATTERN` (dòng 43–45) trong phạm vi `1..15` (ví dụ `1`, `3.2`, `A.1`) thay vì `\d+` để loại trừ hoàn toàn các số thực thập phân trong bảng như `86.69` hay `47.5`.
   - Khớp danh sách tên mục học thuật chuẩn `_KNOWN_SECTIONS` (dòng 15–41) khi đứng độc lập trên một dòng.
2. **Ghép tiêu đề bị tách 2 dòng (`detect_section`, dòng 86–99):**
   - Một số mẫu LaTeX tách số mục và tên mục thành 2 dòng liên tiếp (ví dụ `"3\nOUR METHOD"`). Hàm kiểm tra nếu dòng hiện tại chỉ là số mục hợp lệ và dòng kế tiếp viết hoa toàn bộ (`isupper()`) hoặc thuộc `_KNOWN_SECTIONS`, thuật toán ghép hai dòng lại trước khi kiểm tra `_is_section_heading()`.
   - Nếu trang không chứa tiêu đề mới, hàm giữ nguyên `current_section` kế thừa từ trang trước (`"Title / Abstract"` ở trang 1).

### 2.3. Đọc từng trang và gắn Metadata (`load_pdfs_with_metadata`, dòng 102–147)
- Duyệt theo thứ tự bảng chữ cái `sorted(Path(pdf_dir).glob("*.pdf"))`, nạp từ điển từ `data/metadata.json` (fallback sang giá trị mặc định nếu file chưa khai báo).
- Tự động sinh `document_id` (slug hóa từ tên file) và `source_url` (lấy từ `doi_url`).
- Duyệt từng trang `page_idx` (`page = page_idx + 1`), bỏ qua trang trắng/ảnh quét không có text (`if not cleaned: continue`), trả về danh sách `pages_data` giữ nguyên ranh giới trang.

---

## 3. Phân Tích Module Phân Mảnh Văn Bản (`src/chunker.py`)

### 3.1. Thuật toán Recursive Chunking (Chiến lược chính, dòng 27–100)
Thay vì cắt thô theo độ dài cố định, `recursive_split()` bảo toàn cấu trúc ngữ nghĩa tự nhiên theo thứ tự ưu tiên `separators = ("\n\n", "\n", ". ", " ", "")`:

1. **Tách thân đệ quy không overlap (`_recursive_split_no_overlap`, dòng 27–66):**
   - **Điều kiện dừng:** Nếu `len(cleaned) <= chunk_size`, trả về nguyên khối `[cleaned]`.
   - **Chọn dấu phân tách tốt nhất:** Tìm separator đầu tiên trong `separators` có mặt trong văn bản; tách thành danh sách `splits`.
   - **Gom mảnh tham lam (Greedy Merging):** Cộng dồn từng `part` vào `current` miễn sao `len(piece) <= chunk_size`. Khi vượt ngưỡng, đẩy `current` vào `chunks`; nếu bản thân `part_stripped` vẫn lớn hơn `chunk_size` và còn separator cấp thấp hơn, gọi đệ quy xuống `separators[1:]`.
2. **Chống lặp overlap & chống cắt ngang từ (`recursive_split`, dòng 82–100):**
   - Tính phần thân hiệu dụng `effective_body = max(100, chunk_size - overlap)` (`800 - 120 = 680` ký tự) để truyền vào `_recursive_split_no_overlap()`. Cách làm này đảm bảo tổng độ dài sau khi cộng overlap không bị phình vượt quá `chunk_size` và tránh lỗi gắn overlap lặp lại ở các tầng đệ quy sâu.
   - Hàm `_extract_word_safe_prefix(prev_chunk, overlap)` (dòng 69–79) cắt `overlap` ký tự cuối của chunk trước nhưng dời điểm bắt đầu đến sau khoảng trắng đầu tiên (`tail.find(" ")`), đảm bảo phần gối đầu không cắt đứt giữa một từ.

### 3.2. Thuật toán Fixed-size Chunking (Baseline đối chiếu, dòng 4–24)
- Sử dụng cửa sổ trượt cố định với bước nhảy `step = chunk_size - overlap` (`680` ký tự).
- Lưu thêm `start_char` và `end_char` để truy vết vị trí ký tự trên trang. Độ phức tạp thời gian là $O(N)$ theo số ký tự.

### 3.3. Chuẩn hóa Schema Metadata (`_build_chunk_record` & `build_chunks`, dòng 125–180)
- Đánh số `chunk_id` tăng dần liên tục `0 .. N-1` trên toàn bộ corpus.
- Mỗi chunk mang đủ **14 trường chuẩn hóa**: 6 trường bắt buộc (`chunk_id`, `text`, `source`, `page`, `section`, `strategy`) và 8 trường học thuật/truy vết (`document_id`, `source_url`, `title`, `authors`, `year`, `venue`, `document_type`, `doi_url`).
- Hàm `chunk_statistics()` (dòng 103–122) tính tổng số chunk, độ dài `min`, `mean`, `median`, `max` phục vụ phân tích thực nghiệm.

---

## 4. Phân Tích Module Lập Chỉ Mục & Truy Xuất Lai (`src/retriever.py`)

### 4.1. Kiến trúc đồng bộ hai chỉ mục (`HybridRetriever.__init__`, dòng 14–36)
Cả hai nhánh đều xây dựng trên **cùng một danh sách `self.chunks`** và ánh xạ qua `self.chunk_map = {c["chunk_id"]: c}` để đảm bảo `idx` trong FAISS và `idx` trong mảng điểm BM25 ánh xạ tới cùng một `chunk_id`:
1. **Nhánh Semantic (`FAISS IndexFlatIP`, dòng 28–32):**
   - Mã hóa toàn bộ `texts` bằng `paraphrase-multilingual-MiniLM-L12-v2` (384 chiều) với `batch_size=64` và `normalize_embeddings=True`.
   - Do vector đã chuẩn hóa L2 ($\|v\|_2 = 1$), tích vô hướng trong `IndexFlatIP` chính xác bằng Cosine Similarity: $\cos(q, d) = q \cdot d$.
2. **Nhánh Keyword (`BM25Okapi`, dòng 9–10, 34–36):**
   - Tokenize bằng `simple_tokenize()` dùng regex `\w+` với cờ `re.UNICODE` (giữ nguyên dấu tiếng Việt và ký tự thuật ngữ tiếng Anh/số).

### 4.2. Truy xuất ứng viên & Lọc theo tài liệu (dòng 38–79)
- **Pre-filtering theo `selected_sources` (dòng 95–99):** Tạo tập hợp `valid_ids` các `chunk_id` thuộc các tài liệu được người dùng chọn. Nếu `valid_ids` rỗng, trả về `[]` ngay.
- **`_semantic_candidates` (dòng 38–57):** Khi không lọc nguồn, FAISS chỉ cần tìm `min(limit, N)`; khi có `valid_ids`, đặt `search_limit = len(self.chunks)` để đảm bảo lấy đủ `limit` (`candidate_n = 8`) ứng viên hợp lệ sau khi lọc.
- **`_keyword_candidates` (dòng 59–79):** Sắp xếp giảm dần theo điểm BM25 và **dừng sớm** tại `if score <= 0.0: break`. Điều này rất quan trọng vì nếu câu hỏi không trùng bất kỳ từ khóa nào, các chunk có điểm `0.0` sẽ không bị đưa vào RRF gây nhiễu thứ hạng.

### 4.3. Hợp nhất thứ hạng Reciprocal Rank Fusion — RRF (`search`, dòng 81–140)
Hỗ trợ 3 chế độ (`hybrid` làm mặc định chính theo mục 3.3; `semantic` và `keyword` phục vụ đối chiếu qua `compare_search_modes()`):
- Lấy `faiss_ranked` (Top-8) và `bm25_ranked` (Top-8).
- Cộng dồn điểm RRF theo thứ hạng (bắt đầu từ `rank = 1`):
  $$\text{RRF}(cid) = \sum_{r \in \{\text{FAISS}, \text{BM25}\}} \frac{1}{\text{rrf\_k} + \text{rank}_r(cid)}, \quad \text{với } \text{rrf\_k} = 60$$
- Sắp xếp giảm dần theo điểm RRF và lấy `Top-K` (`K = 3` khi đánh giá, `K = 5` mặc định trên giao diện), đo thời gian thực thi bằng `time.perf_counter()` (đơn vị `ms`).
- **Độ phức tạp truy vấn:** $O(T_q \cdot d + N \cdot d)$ cho mã hóa và quét FAISS FlatIP cộng $O(N \log N)$ cho sắp xếp điểm BM25, thực tế đạt ~`33–43 ms` trên `1.431` chunks.

---

## 5. Phân Tích Module RAG Engine & Điều Phối LLM (`src/rag_engine.py`)

### 5.1. Quản lý khóa API & Xoay vòng Model chịu lỗi (dòng 59–139)
1. **Đọc khóa linh hoạt (`resolve_gemini_api_key`, dòng 59–83):** Kiểm tra theo 5 cấp ưu tiên: tham số nhập trên UI → biến `GEMINI_API_KEY` trong code → `.streamlit/secrets.toml` (đọc bằng `tomllib` chuẩn Python 3.12) → file `.env` → biến môi trường hệ điều hành.
2. **Chuẩn hóa tên & Fallback Pool (`normalize_model_name`, `_generate_with_fallback`, dòng 86–139):**
   - `normalize_model_name()` xử lý các biến thể như `models/gemini-4.0-hydrogen` → `gemini-4-hydrogen`.
   - `_generate_with_fallback()` duy trì tập `_EXHAUSTED_MODELS` ở cấp phiên chạy để ghi nhớ các model đã gặp lỗi `404` hoặc `429` (hạn mức Free Tier 20 req/ngày), tự động xoay vòng qua `FALLBACK_MODEL_POOL` gồm 12 model (mặc định bắt đầu từ `gemini-3.8-flash`) khi gặp `404`, `429` hoặc `503`.
   - Lọc danh sách model văn bản động (`list_available_models`, dòng 148–172), loại trừ các model tạo ảnh hoặc không hỗ trợ chat thông qua `_is_supported_text_model()`.

### 5.2. Đóng gói Context, Prompting & Các hàm suy luận (dòng 175–354)
- **`build_context()` (dòng 175–184):** Format từng chunk thành khối tường minh kèm `[Nguồn i | File | Strategy | Chunk ID | Authors | Year | Title | Section | Trang]` giúp LLM nhận biết chính xác ranh giới từng tài liệu để trích dẫn.
- **`SYSTEM_PROMPT` & `AGENT_PROFILES` (dòng 30–56):** Ép 5 ràng buộc cứng (chỉ dùng context, báo thiếu thông tin khi không đủ, bắt buộc gắn `[Authors, Year, Section, trang X]`, tách bạch từng nguồn khi tổng hợp, trả lời tiếng Việt học thuật), kết hợp 3 vai trò Agent (*Chuẩn*, *So sánh & Phản biện*, *Tóm tắt Học thuật Súc tích*).
- **`generate_answer()` & `generate_no_rag_answer()` (dòng 193–269):** Bắt `genai_errors.APIError` an toàn để không làm sập ứng dụng khi hết quota API, trả về kèm `context_tokens_est` (ước lượng `round(words * 1.33)`).
- **`evaluate_chunking_comparison()` & `judge_rag_answer()` (dòng 272–354):** Hỗ trợ so sánh định tính `Recursive` vs `Fixed-size` và chấm điểm tự động 4 tiêu chí (`correctness`, `completeness`, `faithfulness`, `citation_correctness` thang 1–5) bằng cách trích xuất khối JSON từ đầu ra LLM.

---

## 6. Phân Tích Giao Diện Người Dùng (`app.py`)

### 6.1. Tối ưu tài nguyên & Quản lý trạng thái Streamlit
- **Cache hai tầng:** `@st.cache_resource` cho `get_embedder()` và `init_pipeline()` giữ mô hình SentenceTransformer và chỉ mục FAISS/BM25 trên RAM giữa các lần tương tác; `@st.cache_data(ttl="10m")` cho `get_gemini_models()` tránh gọi lại `models.list()` mỗi lần rerun.
- **Khắc phục lỗi nút lồng nút bằng `st.session_state`:** Kết quả tìm kiếm mới nhất được lưu vào `st.session_state["last_result"]` (dòng 220–230). Nút **"Lưu vào research notebook"** (dòng 257) nằm ngoài khối `if run_search:` nên khi người dùng bấm lưu, Streamlit rerun mà không làm mất câu trả lời và bảng tài liệu đang hiển thị.

### 6.2. Tổ chức 3 phân hệ chức năng
- **Sidebar (dòng 67–144):** Điều chỉnh `Top-K` (`3..8`, mặc định `5`), xem thông số Pipeline, nhập API key tùy chọn, chọn Model Gemini & Chế độ Agent, và `st.form("upload_meta_form")` để tải PDF mới, ghi vào `data/metadata.json`, xóa cache (`st.cache_resource.clear()`) và lập chỉ mục lại.
- **Tab 1 — Hỏi đáp Hybrid RAG (dòng 172–310):** Lọc tài liệu (`selected_sources`), bật/tắt đối chiếu No-RAG, hiển thị câu trả lời, bảng `st.dataframe` với `LinkColumn` cho `DOI / URL`, expander xem nguyên văn từng chunk, và xuất Research Notebook ra `.md`.
- **Tab 2 — So sánh Retrieval (dòng 314–370):** Gọi `retriever.compare_search_modes()` để đối chiếu `Keyword (BM25)`, `Semantic (FAISS)` và `Hybrid (RRF)`.
- **Tab 3 — Đối chiếu Chunking (dòng 375–483):** Thống kê và chạy so sánh trực tiếp `Recursive (Chính)` với `Fixed-size (Baseline)` trên cùng câu hỏi, kèm tùy chọn gọi AI nhận xét.

---

## 7. Phân Tích Module Đánh Giá (`eval/evaluate.py`)

### 7.1. Độ đo Retrieval (dòng 23–35, 84–133)
- `is_relevant()` kiểm tra khớp cặp `(source, page)` với `ground_truth`.
- Tính 5 chỉ số xếp hạng tại $K=3$: `Precision@3`, `Recall@3` (chặn trên tại `1.0` bằng `min(1.0, ...)`), `Hit@3`, `MRR`, và `nDCG@3` (`compute_ndcg_at_k` tính $\text{DCG} = \sum \frac{\text{rel}_i}{\log_2(i+2)}$ chia cho $\text{IDCG}$ theo `total_gt_units`), cùng độ trễ `Avg_Latency_ms` và `Avg_Context_Tokens_Est`.

### 7.2. Kiểm tra Citation & Chấm điểm LLM (dòng 37–63, 135–161)
- **`check_citation_grounding()`:** Dùng regex `r"\[([^\[\]]+?trang\s+(\d+))\]"` trích xuất mọi trích dẫn trong câu trả lời và đối chiếu xem có chunk nào trong Top-K khớp cả số trang `page == page_num` lẫn tên tác giả/năm/tên file hay không, tính `citation_grounding_rate`.
- **Tích hợp `--eval-llm`:** Sinh câu trả lời trên tập `--llm-strategies` (mặc định `["recursive"]` để tiết kiệm quota Free Tier), chấm thêm 4 tiêu chí qua `judge_rag_answer()` (tắt được bằng `--skip-judge`).

### 7.3. Trích xuất trường hợp định tính & Báo cáo tự động (dòng 195–307)
- `build_qualitative_highlights()` tự động chọn ra 3 trường hợp tiêu biểu từ log thực nghiệm: ca tốt nhất (`max(P@3 + R@3, MRR)`), ca thất bại/thấp nhất (`min(Hit@3, MRR, P@3)`) và ca có chênh lệch lớn nhất giữa `Recursive` và `Fixed-size`.
- `write_markdown_report()` xuất tự động bảng biểu định lượng và kết quả định tính ra `eval/evaluation_report.md` bên cạnh các tệp JSON (`results_recursive.json`, `results_fixed.json`, `comparison_summary.json`).
