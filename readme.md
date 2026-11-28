# Trợ lý Nghiên cứu Đa Tài Liệu (Hybrid RAG)

Ứng dụng **Retrieval-Augmented Generation (RAG)** hỗ trợ đọc, tìm kiếm, so sánh và tổng hợp thông tin từ nhiều bài báo / tài liệu nghiên cứu PDF, kèm trích dẫn nguồn (`Authors`, `Year`, `Section`, `Trang`) và bảng đối chiếu tài liệu tham khảo.

Dự án tích hợp đầy đủ các kiến thức cốt lõi:
- **Buổi 1 & 2**: Embedding đa ngôn ngữ (`SentenceTransformer`), Vector Store (`FAISS`), làm sạch PDF theo trang, so sánh **Có RAG vs Không RAG (No-RAG)**.
- **Buổi 3**: Keyword Search (`BM25`), Semantic Search (`FAISS`), **Hybrid Search** kết hợp bằng **Reciprocal Rank Fusion (RRF, $k=60$)** và bảng so sánh 3 chế độ truy xuất.
- **Buổi 4**: Đầy đủ 3 chiến lược Chunking (**Fixed-size**, **Recursive**, **Semantic**), thống kê phân bố chunk, đánh giá định lượng (`Precision@3`, `Recall@3`, `Hit@3`, `MRR`, `nDCG@3`) và đánh giá định tính bằng AI.

---

## 1. Cấu trúc thư mục

```text
research_assistant_rag/
├── .streamlit/
│   └── secrets.toml           # Lưu GEMINI_API_KEY nội bộ (được ignore trong .gitignore)
├── data/
│   ├── pdfs/                  # Chứa tối thiểu 03 file PDF tài liệu nghiên cứu
│   └── metadata.json          # Khai báo metadata học thuật (title, authors, year, venue, document_type, doi_url)
├── src/
│   ├── pdf_processor.py       # Đọc PDF theo từng trang (PyMuPDF), làm sạch text & nhận diện section
│   ├── chunker.py             # 3 chiến lược: Recursive (chính), Fixed-size (baseline), Semantic (embedding)
│   ├── retriever.py           # Hybrid Search (FAISS IndexFlatIP + BM25Okapi + RRF) & so sánh 3 chế độ
│   └── rag_engine.py          # Prompting ép bám nguồn, 3 chế độ Agent, chọn model Gemini, RAG vs No-RAG
├── eval/
│   ├── test_cases.json        # Bộ 15 câu hỏi kiểm thử (5 keyword, 5 semantic, 5 synthesis/comparison)
│   ├── evaluate.py            # Script đo P@3, R@3, Hit@3, MRR, nDCG@3, Latency, Tokens & Citation Grounding
│   ├── results_*.json         # Kết quả đánh giá chi tiết từng chiến lược
│   └── comparison_summary.json# Bảng tổng hợp so sánh & 3 trường hợp phân tích định tính
├── app.py                     # Giao diện Streamlit 3 tab (Hỏi đáp RAG, So sánh Retrieval, Thí nghiệm Chunking)
├── requirements.txt           # Danh sách thư viện Python cần thiết
├── .gitignore
└── readme.md
```

---

## 2. Kiến trúc Pipeline

```text
[1. Ingestion — src/pdf_processor.py]
   data/pdfs/*.pdf + data/metadata.json
   ──► PyMuPDF đọc từng trang ──► clean_pdf_text() (nối từ ngắt dòng, chuẩn hóa ligature & khoảng trắng)
   ──► detect_section() nhận diện tiêu đề mục ──► Gắn metadata học thuật

[2. Chunking — src/chunker.py]
   ├── Fixed-size  : Cắt theo độ dài ký tự cố định (chunk_size=800, overlap=120) + start_char/end_char
   ├── Recursive   : Cắt đệ quy theo ranh giới tự nhiên ("\n\n", "\n", ". ", " ", "") + word-safe overlap
   └── Semantic    : Tách câu ──► embedding ──► cosine distance giữa câu liền kề
                     ──► tách khi dist > percentile(80) (min_chars=250, max_chars=900)
   ──► Chuẩn hóa chunk_id thống nhất (0..N-1) và metadata trên từng chunk

[3. Indexing & Retrieval — src/retriever.py]
   Cùng tập chunk & chunk_id:
   ├── FAISS IndexFlatIP (cosine similarity trên vector chuẩn hóa của paraphrase-multilingual-MiniLM-L12-v2)
   └── BM25Okapi (Unicode tokenizer trên cùng văn bản chunk)
   ──► Lọc trước theo selected_sources (nếu người dùng chọn phạm vi tài liệu)
   ──► Top-8 FAISS + Top-8 BM25 ──► RRF (1 / (60 + rank)) ──► Top-K chunks (hoặc chạy riêng Semantic/Keyword)

[4. Context & Generation — src/rag_engine.py]
   Top-K chunks ──► build_context() kèm [File, Strategy, Chunk ID, Authors, Year, Title, Section, Trang]
   ──► SYSTEM_PROMPT ép chỉ dùng context + báo thiếu thông tin nếu không đủ + gắn citation
   ──► Chế độ Agent (Chuẩn / So sánh & Phản biện / Tóm tắt Súc tích)
   ──► Gemini API (mặc định gemini-3.8-flash, hỗ trợ chọn động các model khả dụng)

[5. UI & Evaluation — app.py & eval/evaluate.py]
   ├── Tab 1: Hỏi đáp RAG, đối chiếu No-RAG, bảng tài liệu đã dùng, lưu & xuất Research Notebook (.md)
   ├── Tab 2: So sánh trực tiếp Keyword (BM25) vs Semantic (FAISS) vs Hybrid (RRF)
   ├── Tab 3: Thống kê 3 bộ chunks, so sánh 3 chiến lược Chunking trên cùng query & AI đánh giá
   └── eval/evaluate.py: Đánh giá định lượng & trích xuất 3 case định tính
```

---

## 3. Các bước cài đặt (Windows PowerShell)

### Bước 1: Di chuyển vào thư mục dự án
```powershell
cd ".\Code\research_assistant_rag"
```

### Bước 2: Cài đặt Python 3.12
Kiểm tra các phiên bản Python đang có trên máy:
```powershell
py -0
```
- Nếu đã có Python `3.12` (hoặc `3.13`), bỏ qua bước cài đặt.
- Nếu chưa có hoặc đang dùng phiên bản không tương thích (ví dụ Python `3.15` chưa có wheel cho `faiss-cpu`), thoát và xóa `.venv` cũ (nếu có) rồi cài Python `3.12`:
```powershell
deactivate
Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
winget install Python.Python.3.12
```

### Bước 3: Tạo và kích hoạt môi trường ảo `.venv`
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(Nếu PowerShell báo lỗi chặn chạy script, chạy trước lệnh: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.)*

### Bước 4: Cài đặt thư viện
```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### Bước 5: Cấu hình `GEMINI_API_KEY`
Bạn **không cần** đăng ký biến môi trường vào Windows. Chỉ cần chọn **một** trong các cách sau:
1. **File secrets của Streamlit (khuyên dùng)**: mở [.streamlit/secrets.toml](.streamlit/secrets.toml) và điền:
   ```toml
   GEMINI_API_KEY = "YOUR_GEMINI_API_KEY"
   ```
2. **Trực tiếp trong code**: dán vào biến `GEMINI_API_KEY = "..."` tại đầu file `src/rag_engine.py`.
3. **Nhập trực tiếp trên giao diện**: dán vào ô **Gemini API key (tùy chọn)** ở thanh bên trái khi chạy app.

---

## 4. Hướng dẫn chạy ứng dụng & đánh giá

### Chạy giao diện web Streamlit
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```
Sau khi khởi chạy, mở trình duyệt tại `http://localhost:8501`.
- Nếu `data/pdfs/` chưa có tài liệu, dùng mục **Upload tài liệu PDF mới** ở thanh bên trái để tải lên (tối thiểu 03 file PDF) và nhập metadata học thuật.
- Có thể chọn **Chiến lược chunking** (`recursive` / `fixed` / `semantic`), **Phương pháp retrieval** (`hybrid` / `semantic` / `keyword`), **Model Gemini** (`gemini-3.8-flash`, `gemini-4-hydrogen`, ...) và **Chế độ Agent**.

### Chạy script đánh giá định lượng & định tính
- Chạy đánh giá Retrieval cho cả 3 chiến lược Chunking (`recursive`, `fixed`, `semantic`) và so sánh 3 chế độ Retrieval (`keyword`, `semantic`, `hybrid`):
```powershell
.\.venv\Scripts\python.exe -m eval.evaluate
```
- Chạy kèm sinh câu trả lời LLM và kiểm tra **Citation Grounding** (dùng model mặc định `gemini-4-hydrogen` hoặc chỉ định qua `--model`):
```powershell
.\.venv\Scripts\python.exe -m eval.evaluate --eval-llm --model gemini-4-hydrogen
```
Kết quả chi tiết được lưu tại `eval/results_recursive.json`, `eval/results_fixed.json`, `eval/results_semantic.json` và `eval/comparison_summary.json`.
