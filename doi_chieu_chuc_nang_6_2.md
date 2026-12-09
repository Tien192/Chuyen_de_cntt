# Đối Chiếu Chức Năng Bắt Buộc (Mục 6.2) Trên Project, Mã Nguồn & Giao Diện

Tài liệu này ánh xạ chi tiết từng yêu cầu trong **Mục 6.2 – Chức năng bắt buộc** của đề tài **Project 3: Trợ lý Nghiên cứu Đa Tài Liệu** sang chức năng thực tế của hệ thống, vị trí cài đặt trong mã nguồn và thành phần tương ứng trên giao diện web Streamlit.

---

## Bảng Tổng Hợp Ánh Xạ Nhanh

| STT | Yêu cầu Mục 6.2 | Chức năng trên Project | File & Hàm / Biến chính trong Code | Thành phần trên Giao diện (`app.py`) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Truy vấn toàn corpus hoặc giới hạn theo tài liệu chọn | Lọc phạm vi tài liệu trước khi xếp hạng BM25 & FAISS | `app.py` (dòng 154–159, 201)<br>`src/retriever.py` (`valid_ids`, dòng 95–99) | Ô đa chọn **Chọn phạm vi tài liệu truy vấn (để trống = toàn bộ corpus)** phía trên 3 Tab |
| 2 | Hỏi về khái niệm, phương pháp, dữ liệu, kết quả, ưu/nhược điểm, kết luận | Truy xuất Hybrid RAG + Prompting học thuật + Nhận diện section chuẩn | `src/rag_engine.py` (`AGENT_PROFILES`, `SYSTEM_PROMPT`, `generate_answer`)<br>`src/pdf_processor.py` (`_KNOWN_SECTIONS`, `detect_section`) | **Tab 1**: Ô **Câu hỏi nghiên cứu** + nút **Tìm kiếm & tổng hợp**; Sidebar: **Chế độ Agent** |
| 3 | Hỗ trợ câu hỏi so sánh nhiều phương pháp / tài liệu | Agent So sánh & Phản biện + Context phân tách nguồn | `src/rag_engine.py` (`AGENT_PROFILES["Chuyên gia So sánh & Phản biện"]`, Quy tắc 4 `SYSTEM_PROMPT`, `build_context`)<br>`eval/test_cases.json` (`SYN-01..SYN-05`) | **Tab 1** + chọn **Chế độ Agent = Chuyên gia So sánh & Phản biện** ở Sidebar |
| 4 | Tổng hợp nhiều nguồn phải gắn citation từng ý / nhóm ý | Ép gắn `[Authors, Year, Section, trang X]` + Kiểm chứng Grounding | `src/rag_engine.py` (Quy tắc 3–4 `SYSTEM_PROMPT`, `build_context`)<br>`eval/evaluate.py` (`check_citation_grounding`, `judge_rag_answer`) | **Tab 1**: Vùng **Câu trả lời** (kèm citation) + Expander **Xem chi tiết các chunk đã truy xuất** |
| 5 | Hiển thị danh sách tài liệu đã dùng (`title`, `authors`, `year`, `section/page`, `DOI/URL`) | Khử trùng lặp chunk đã truy xuất và trình bày bảng tài liệu tham khảo | `src/pdf_processor.py` (`load_pdfs_with_metadata`)<br>`src/chunker.py` (`_build_chunk_record`)<br>`app.py` (`unique_refs`, dòng 261–285) | **Tab 1**: Bảng **Danh sách tài liệu đã sử dụng** (7 cột, link `DOI / URL` bấm mở trực tiếp) |
| 6 | Upload tài liệu, chọn corpus & lưu Research Notebook cá nhân | Upload PDF + lưu `metadata.json` + re-index; chọn corpus; lưu & tải `.md` | `app.py`: Upload (dòng 112–143), Corpus (dòng 154–159), Notebook (dòng 32, 257–259, 295–309) | Sidebar: **Upload tài liệu PDF mới**; Chính: **Phạm vi tài liệu**; Tab 1: **Lưu vào research notebook** & **Tải xuống notebook (.md)** |

---

## Phân Tích Chi Tiết Từng Chức Năng

### 1. Truy vấn trên toàn bộ corpus hoặc giới hạn theo một số tài liệu được chọn
- **Trên Project:** Cho phép người nghiên cứu tìm kiếm xuyên suốt toàn bộ kho PDF (`paper_ner.pdf`, `paper_lora.pdf`, `paper_rag.pdf`, `Big-data-concepts-technology-and-architecture.pdf`...) hoặc khoanh vùng chỉ trong 1–2 bài báo cụ thể để tránh nhiễu từ tài liệu ngoài phạm vi quan tâm. Bộ lọc được áp dụng đồng nhất cho cả hỏi đáp RAG (Tab 1), kiểm thử đối chiếu Retrieval (Tab 2) và đối chiếu Chunking (Tab 3).
- **Trên Code:**
  - [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L57) trích danh sách file duy nhất `all_sources = sorted({c["source"] for c in chunks})`.
  - [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L154-L159) tạo widget `st.multiselect(..., options=all_sources, key="selected_sources")` và truyền `selected_sources if selected_sources else None` vào `retriever.search()` (dòng 201), `retriever.compare_search_modes()` (dòng 337) và Tab 3 (dòng 420, 427).
  - [retriever.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/retriever.py#L95-L99) thực hiện tiền lọc (pre-filtering): tạo tập `valid_ids = {c["chunk_id"] for c in self.chunks if c["source"] in selected_sources}`. Khi `valid_ids` khác `None`, nhánh FAISS mở rộng `search_limit = len(self.chunks)` (dòng 45) và nhánh BM25 lọc theo `cid in valid_ids` (dòng 75) để đảm bảo luôn lấy đủ `candidate_n = 8` ứng viên thuộc tài liệu đã chọn.
- **Trên Giao diện:** Ô đa chọn **Chọn phạm vi tài liệu truy vấn (để trống = toàn bộ corpus)** đặt cố định phía trên 3 Tab để người dùng chọn/bỏ chọn từng file PDF bất kỳ lúc nào.

---

### 2. Hỏi về khái niệm, phương pháp, dữ liệu, kết quả thực nghiệm, ưu điểm, hạn chế và kết luận
- **Trên Project:** Hỗ trợ đầy đủ các dạng truy vấn nghiên cứu học thuật trên văn bản tiếng Việt lẫn tài liệu gốc tiếng Anh; đảm bảo khi ngữ cảnh không chứa thông tin thì hệ thống thông báo thiếu dữ liệu thay vì tự bịa đặt.
- **Trên Code:**
  - [pdf_processor.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/pdf_processor.py#L15-L41) định nghĩa `_KNOWN_SECTIONS` (`abstract`, `introduction`, `method`, `experiments`, `results`, `discussion`, `limitations`, `conclusion`, ...) và `detect_section()` (dòng 86–99) để gắn đúng nhãn mục cho các chunk chứa phương pháp, dữ liệu, kết quả hay hạn chế.
  - [rag_engine.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/rag_engine.py#L28-L50) định nghĩa `AGENT_PROFILES` (*Trợ lý Nghiên cứu Chuẩn*, *Chuyên gia So sánh & Phản biện*, *Tóm tắt Học thuật Súc tích*) và `SYSTEM_PROMPT` với Quy tắc 1 (chỉ dùng `NGỮ CẢNH`), Quy tắc 2 (báo `"Tài liệu hiện tại không cung cấp đủ thông tin để trả lời câu hỏi này."` khi thiếu dữ liệu) và Quy tắc 5 (giữ thuật ngữ chuyên ngành tiếng Anh).
  - [test_cases.json](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/eval/test_cases.json) kiểm chứng các nhóm câu hỏi này qua `KW-01..KW-05` và `SEM-01..SEM-05`.
- **Trên Giao diện:** Tại **Tab 1 – Hỏi đáp & Nghiên cứu (Hybrid RAG)**, người dùng nhập câu hỏi vào ô **Câu hỏi nghiên cứu** (`key="query_input"`), tùy chọn **Chế độ Agent** ở thanh bên trái, có thể bật công tắc **So sánh thêm câu trả lời Không RAG (No-RAG baseline)** và bấm nút **Tìm kiếm & tổng hợp**.

---

### 3. Hỗ trợ câu hỏi so sánh hai hoặc nhiều phương pháp / tài liệu
- **Trên Project:** Cho phép hỏi đối chiếu giữa hai hoặc nhiều bài báo (ví dụ: *so sánh LoRA và RAG về cách cập nhật tri thức*, *so sánh UniversalNER và LoRA về mục tiêu huấn luyện*, *tổng hợp hạn chế suy luận từ cả 3 tài liệu*), buộc LLM tách bạch rõ từng nguồn nói gì.
- **Trên Code:**
  - [rag_engine.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/rag_engine.py#L33-L37) cung cấp profile **`"Chuyên gia So sánh & Phản biện"`** hướng dẫn mô hình ưu tiên đối chiếu điểm giống/khác, ưu điểm, hạn chế, giả định và kết quả giữa từng tài liệu/phương pháp (có thể trình bày dạng bảng hoặc gạch đầu dòng theo từng nguồn).
  - [rag_engine.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/rag_engine.py#L49) (Quy tắc 4 của `SYSTEM_PROMPT`): *"Khi tổng hợp hoặc so sánh từ nhiều tài liệu, phải tách bạch rõ nguồn nào nói gì; TUYỆT ĐỐI không gộp các kết luận khác nhau thành một khẳng định chung không có căn cứ."*
  - [rag_engine.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/rag_engine.py#L175-L184) (`build_context()`): đánh số `[Nguồn 1]`, `[Nguồn 2]`... kèm tên file, tác giả, năm và tiêu đề riêng cho từng chunk.
  - [test_cases.json](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/eval/test_cases.json#L123-L216) bao gồm 05 câu tổng hợp đa nguồn (`SYN-01..SYN-05`), trong đó `SYN-01`, `SYN-02`, `SYN-03` là câu hỏi so sánh phương pháp (`synthesis_comparison`).
- **Trên Giao diện:** Người dùng chọn **Chế độ Agent = `Chuyên gia So sánh & Phản biện`** ở Sidebar (tùy chọn chọn 2–3 bài báo cần đối chiếu ở ô phạm vi tài liệu), nhập câu hỏi so sánh tại **Tab 1** và bấm **Tìm kiếm & tổng hợp**.

---

### 4. Khi tổng hợp từ nhiều nguồn, câu trả lời phải gắn citation cho từng ý hoặc từng nhóm ý
- **Trên Project:** Mọi luận điểm sinh ra trong câu trả lời đều bắt buộc đính kèm trích dẫn ngay sau câu theo đúng định dạng chuẩn `[Authors, Year, Section, trang X]` và có cơ chế kiểm tra tính hợp lệ của trích dẫn đó.
- **Trên Code:**
  - [rag_engine.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/rag_engine.py#L48) (Quy tắc 3 của `SYSTEM_PROMPT`): *"Mọi ý hoặc nhóm ý đều PHẢI gắn trích dẫn ngay sau câu theo định dạng: `[Authors, Year, Section, trang X]`."*
  - [evaluate.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/eval/evaluate.py#L37-L63) (`check_citation_grounding()`) trích xuất mọi cặp `[... trang X]` bằng regex và xác minh tác giả/năm/tên file cùng số trang có thực sự nằm trong Top-K chunk đã truy xuất hay không; kết hợp [evaluate.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/eval/evaluate.py#L145-L159) (`judge_rag_answer()`) đánh giá `Citation Correctness`.
- **Trên Giao diện:**
  - Khối **Câu trả lời** ở **Tab 1** hiển thị trực tiếp các trích dẫn nội dòng (inline citations) cuối mỗi ý/nhóm ý.
  - Expander **Xem chi tiết các chunk đã truy xuất (Metadata & Text)** ([app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L287-L293)) cho phép người dùng mở kiểm tra nguyên văn đoạn text tại `chunk_id`, `source`, `page`, `section` được trích dẫn.

---

### 5. Hiển thị danh sách tài liệu đã sử dụng gồm tiêu đề, tác giả, năm, trang/section và DOI/URL
- **Trên Project:** Sau mỗi câu trả lời, hệ thống liệt kê đầy đủ danh mục các tài liệu tham khảo đã tham gia vào ngữ cảnh, không trùng lặp các bản ghi giống hệt nhau về `(file, trang, section)`, kèm liên kết gốc `DOI / URL`.
- **Trên Code:**
  - [pdf_processor.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/pdf_processor.py#L102-L147) và [chunker.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/src/chunker.py#L125-L145) gắn đầy đủ metadata (`document_type`, `title`, `authors`, `year`, `section`, `page`, `doi_url`, `source_url`, `document_id`) vào từng chunk.
  - [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L261-L285) gom nhóm khử trùng lặp theo khóa `(c["source"], c["page"], c["section"])` vào `unique_refs` và hiển thị bằng `st.dataframe()` với `st.column_config.LinkColumn("DOI / URL")`.
- **Trên Giao diện:** Mục **Danh sách tài liệu đã sử dụng** nằm ngay dưới câu trả lời ở **Tab 1**, hiển thị bảng gồm 7 cột: `Loại`, `Tiêu đề`, `Tác giả`, `Năm`, `Section / Trang`, `DOI / URL` (bấm mở trực tiếp bài báo gốc) và `RRF Score`.

---

### 6. Chức năng khuyến khích: Upload tài liệu, lựa chọn corpus và lưu Research Notebook cá nhân
- **6.1. Upload tài liệu PDF mới kèm Metadata & tự động cập nhật Index:**
  - **Trên Code:** [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L112-L143) sử dụng `st.file_uploader` + `st.form("upload_meta_form")` thu thập `title`, `authors`, `year`, `venue`, `document_type` (`Paper`/`Report`/`Technical note`), `doi_url`; ghi file PDF vào `data/pdfs/`, cập nhật `data/metadata.json`, gọi `st.cache_resource.clear()` để giải phóng index cũ và `st.rerun()` để lập chỉ mục lại ngay lập tức.
  - **Trên Giao diện:** Thanh bên trái (Sidebar) → mục **Upload tài liệu PDF mới** → chọn file PDF → điền form metadata → bấm nút **Lưu & cập nhật index**.
- **6.2. Lựa chọn Corpus:** *(Đã mô tả chi tiết ở Mục 1)* — qua `selected_sources` trong `app.py` và `valid_ids` trong `src/retriever.py`.
- **6.3. Lưu Research Notebook cá nhân & Xuất Markdown:**
  - **Trên Code:** [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L32) khởi tạo `st.session_state["notebook"] = []`; [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L229-L259) lưu kết quả vào `st.session_state["last_result"]` để nút bấm lưu không bị mất trạng thái khi Streamlit rerun, rồi nối `{query, answer}` vào `notebook`; [app.py](file:///d:/Documents/CAO-HOC/HK2.2026-2027/Chuyên%20đề%20CNTT/Code/research_assistant_rag/app.py#L295-L309) tổng hợp nội dung thành chuỗi Markdown và cho tải về qua `st.download_button(..., file_name="research_notebook.md")`.
  - **Trên Giao diện:** Ở **Tab 1**, bấm nút **Lưu vào research notebook** ngay dưới câu trả lời; cuộn xuống cuối trang xem mục **Research notebook cá nhân** (mỗi ghi chú nằm trong một khung mở rộng `Ghi chú #idx: ...`) và bấm **Tải xuống notebook (.md)** để lưu về máy.
