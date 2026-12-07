1. Khởi chạy phần mềm

Mở PowerShell tại thư mục research_assistant_rag, kích hoạt môi trường ảo .venv và chạy:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Sau khi khởi động, mở trình duyệt tại http://localhost:8501.

2. Thanh cấu hình bên trái (Sidebar)
A. Cấu hình hệ thống
    1. Số chunk đưa vào context (Top-K):
        - Thanh trượt từ 3 đến 8 (mặc định 5; khuyến nghị 3 hoặc 5 theo chuẩn Hybrid Search).
        - Chọn số lượng đoạn văn bản (chunk) tốt nhất được đưa vào ngữ cảnh cho LLM trả lời.

    2. Thông số Pipeline (nhấn để mở rộng):
        - Hiển thị cấu hình cố định của hệ thống: Recursive Chunking (chunk_size=800, overlap=120), Hybrid Search (BM25 Top-8 + FAISS Top-8 → RRF k=60), mô hình embedding paraphrase-multilingual-MiniLM-L12-v2, và vector index FAISS IndexFlatIP.

    3. Gemini API key (tùy chọn):
        - Ô nhập dạng mật khẩu để dùng tạm một API key khác trong phiên hiện tại.
        - Nếu đã lưu key trong .streamlit/secrets.toml hoặc biến GEMINI_API_KEY ở rag_engine.py, bạn để trống ô này.

    4. Model Gemini:
        - Tự động liệt kê các model văn bản khả dụng theo API key (mặc định gemini-3.8-flash).
        - Nếu model đang chọn gặp sự cố quá tải (503) hoặc 404/429, hệ thống tự động fallback sang gemini-3.8-flash → gemini-3.7-flash → gemini-3.5-flash.

    5. Chế độ Agent:
        - Trợ lý Nghiên cứu Chuẩn (mặc định): Tổng hợp đầy đủ khái niệm, phương pháp, dữ liệu và kết quả thực nghiệm kèm trích dẫn.
        - Chuyên gia So sánh & Phản biện: Ưu tiên đối chiếu điểm giống/khác, ưu điểm, hạn chế giữa các nguồn/phương pháp.
        - Tóm tắt Học thuật Súc tích: Trình bày cô đọng theo cấu trúc Mục tiêu → Phương pháp → Kết quả chính → Hạn chế.

B. Upload tài liệu PDF mới
    1. Bấm Browse files (hoặc kéo thả file) ở2. mục Chọn file PDF.

    2. Điền thông tin metadata học thuật của tài liệu:
        - Tiêu đề tài liệu, Tác giả (vd: Zhou et al.), Năm công bố, Hội nghị / Tạp chí, Loại tài liệu (Paper, Report, Technical note), DOI / URL.

    3. Bấm Lưu & cập nhật index:
        - File PDF được lưu vào data/pdfs/, metadata được ghi vào metadata.json, cache được xóa và hệ thống tự động lập chỉ mục lại để truy vấn ngay.

3. Bộ lọc phạm vi tài liệu (Khu vực chính)
    - Ô Chọn phạm vi tài liệu truy vấn (để trống = toàn bộ corpus):
        + Để trống: Truy vấn tìm kiếm trên tất cả các file PDF đang có trong data/pdfs/.
        + Chọn 1 hoặc nhiều file: Chỉ truy xuất thông tin trong các tài liệu đã chọn (áp dụng đồng bộ cho cả 3 tab bên dưới).

4. Hướng dẫn chi tiết 3 Tab chức năng

Tab 1: Hỏi đáp & Nghiên cứu (Hybrid RAG)

Đây là màn hình làm việc chính để hỏi đáp và tổng hợp đa tài liệu:

    1. Nhập câu hỏi vào ô Câu hỏi nghiên cứu (hỏi khái niệm, phương pháp, số liệu, ưu/nhược điểm hoặc so sánh giữa nhiều bài báo).

    2. (Tùy chọn) Bật công tắc So sánh thêm câu trả lời Không RAG (No-RAG baseline) nếu muốn xem song song hai cột:
        - Cột trái: Câu trả lời có RAG (Bám nguồn) — chỉ dựa trên context truy xuất được.
        - Cột phải: Câu trả lời Không RAG (LLM thuần) — để thấy rõ tác dụng chống bịa đặt và bám tài liệu của RAG.
    
    3. Bấm Tìm kiếm & tổng hợp:
        - Hệ thống chạy Hybrid Search (BM25 + FAISS + RRF) và hiển thị câu trả lời kèm trích dẫn dạng [Authors, Year, Section, trang X]. Nếu ngữ cảnh không đủ, hệ thống sẽ báo thiếu thông tin thay vì tự suy diễn.
        - Dòng chú thích bên dưới hiển thị: chiến lược chunking, phương pháp retrieval, model thực tế đã chạy, chế độ Agent, độ trễ (ms) và ước lượng số token/từ của context.

    4. Danh sách tài liệu đã sử dụng: Bảng tổng hợp các nguồn được đưa vào câu trả lời (Loại, Tiêu đề, Tác giả, Năm, Section / Trang, liên kết DOI / URL bấm mở được, và RRF Score).

    5. Xem chi tiết các chunk đã truy xuất (Metadata & Text): Mở rộng để kiểm tra nguyên văn từng đoạn chunk (chunk_id, strategy, tên file, số trang, section, điểm số) nhằm đối chiếu tính chính xác của trích dẫn.
    
    6.Research notebook cá nhân:
        - Bấm Lưu vào research notebook ngay dưới câu trả lời để lưu cặp Câu hỏi – Trả lời vào ghi chú phiên làm việc.
        - Cuối trang hiện danh sách các ghi chú đã lưu và nút Tải xuống notebook (.md) để xuất toàn bộ ghi chú ra file Markdown.

Tab 2: So sánh Retrieval (BM25 / FAISS / Hybrid)

Dùng để kiểm chứng lý do lựa chọn Hybrid Search:

    1. Nhập truy vấn vào ô Truy vấn kiểm thử Retrieval (ví dụ: truy vấn chứa mã/thuật ngữ chính xác hoặc câu diễn đạt theo nghĩa).

    2. Bấm So sánh 3 phương pháp Retrieval.

    3. Xem bảng đối chiếu kết quả Top-K của Keyword (BM25), Semantic (FAISS) và Hybrid (RRF) trên cùng tập chunk Recursive (hiển thị Rank, Chunk ID, Tài liệu, Trang, Section, Score, Latency (ms) và đoạn trích).

Tab 3: Đối chiếu Chunking (Recursive vs Baseline)

Dùng để đánh giá chiến lược chính (Recursive Chunking) so với baseline (Fixed-size Chunking):

    1. Thống kê tập chunks: Bấm Tính thống kê Recursive (chính) vs Fixed-size (baseline) để xem bảng so sánh tổng số chunk, độ dài tối thiểu, trung bình, trung vị và tối đa của hai chiến lược.

    2. Chạy so sánh trên cùng câu hỏi:
        - Nhập câu hỏi vào ô Câu hỏi kiểm thử Recursive vs Fixed-size.
        - (Tùy chọn) Tick Gọi Gemini AI nhận xét so sánh 2 chiến lược để LLM tự phân tích so sánh chất lượng context, mức độ cắt câu và độ chính xác trích dẫn giữa Recursive và Fixed-size.
        - Bấm Chạy so sánh Recursive vs Baseline để xem kết quả song song 2 cột kèm Context đã truy xuất của từng bên.

5. Chức năng đánh giá định lượng qua dòng lệnh (eval/evaluate.py)

Ngoài giao diện web, bạn có thể chạy đánh giá tự động trên toàn bộ bộ 15 test cases (test_cases.json):

- Chỉ đánh giá Retrieval (Precision@3, Recall@3, Hit@3, MRR, nDCG@3, độ trễ, số token context và 3 trường hợp định tính):
```
powershell
.\.venv\Scripts\python.exe -m eval.evaluate
```
- Đánh giá đầy đủ cả Câu trả lời LLM & Citation Correctness (Correctness, Completeness, Faithfulness, Citation Correctness):
```
powershell
.\.venv\Scripts\python.exe -m eval.evaluate --eval-llm --model gemini-4-hydrogen
```

- Kết quả được lưu tại results_recursive.json, results_fixed.json, comparison_summary.json và evaluation_report.md.