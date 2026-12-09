# Bộ 15 Câu Hỏi Vấn Đáp Bảo Vệ & Gợi Ý Trả Lời (Trình Độ Thạc Sĩ)

**Đề tài:** Xây dựng Hệ thống Trợ lý Nghiên cứu Đa Tài Liệu sử dụng Kiến trúc Hybrid RAG (`BM25 + FAISS + RRF`)

---

## Nhóm 1: Tư duy Tiền xử lý Dữ liệu & Chiến lược Chunking

### Câu 1. Về đọc PDF theo từng trang và lỗi ngắt ý qua trang (`src/pdf_processor.py`)
**Câu hỏi:** Bạn chọn đọc từng trang độc lập (`page_idx + 1`) để giữ metadata số trang thay vì nối toàn bộ văn bản. Vậy khi một câu hoặc một bảng biểu bị ngắt đôi giữa cuối trang $p$ và đầu trang $p+1$, hệ thống của bạn đang xử lý thế nào? Điều đó ảnh hưởng ra sao đến embedding và câu trả lời của LLM? Nếu phải giữ metadata trang chính xác mà vẫn không làm đứt câu qua ranh giới trang, bạn sẽ thiết kế cấu trúc dữ liệu như thế nào?

**Gợi ý trả lời:**
- **Hiện trạng trong code (`src/pdf_processor.py` & `src/chunker.py`):** Hệ thống duyệt từng trang `doc[page_idx]` và truyền từng trang riêng lẻ vào `build_chunks()`. Do đó, câu bị ngắt ở cuối trang $p$ sẽ bị tách làm hai chunk riêng thuộc hai trang $p$ và $p+1$ (không có overlap qua ranh giới trang).
- **Ảnh hưởng:** Mảnh câu cụt ở cuối trang $p$ hoặc đầu trang $p+1$ có ngữ nghĩa không trọn vẹn, làm vector embedding bị nhiễu/thiếu thông tin, và nếu chỉ 1 trong 2 mảnh lọt vào Top-K, LLM có thể thiếu vế còn lại (hoặc từ chối trả lời).
- **Giải pháp thiết kế cải tiến:**
  1. Lưu văn bản kèm **offset vị trí trang** hoặc sử dụng cấu trúc `start_page` / `end_page` (đã gợi ý ở mục 3.2 của đề tài): nối chuỗi văn bản của từng section/chương kèm bản đồ ánh xạ `(char_start, char_end) -> page`.
  2. Khi chunking trên chuỗi liên tục đó, mỗi chunk tự động suy ra `start_page` và `end_page` (nếu vắt qua 2 trang thì lưu `page: p` làm trang chính hoặc `pages: [p, p+1]`). Khi trích dẫn sẽ ghi rõ `trang p–(p+1)` mà không làm đứt câu hay bảng biểu.

---

### Câu 2. Về thuật toán nhận diện mục (`detect_section`)
**Câu hỏi:** Hiện tại `detect_section()` chỉ gán **một** nhãn `section` cho cả trang (theo tiêu đề đầu tiên tìm thấy trên trang). Trong trường hợp một trang của bài báo khoa học 2 cột chứa phần cuối của mục *Introduction* và phần đầu của mục *Related Work*, các chunk ở nửa đầu trang đang bị gán nhãn section nào? Sai lệch này ảnh hưởng gì đến độ tin cậy của trích dẫn `[Authors, Year, Section, trang X]`?

**Gợi ý trả lời:**
- **Hiện trạng trong code (`src/pdf_processor.py`):** Hàm `detect_section(cleaned, current_section)` trả về tiêu đề hợp lệ đầu tiên tìm thấy trên trang và gán giá trị đó cho toàn bộ `pages_data` của trang đó. Nếu đầu trang là đoạn cuối của *Introduction* và giữa trang mới xuất hiện `2 RELATED WORK`, toàn bộ trang (bao gồm cả các chunk thuộc *Introduction*) sẽ bị gán thành `2 RELATED WORK`.
- **Ảnh hưởng:** Dù số trang `page` vẫn đúng (người dùng mở đúng trang để kiểm tra), nhãn `Section` trong citation `[Authors, Year, Section, trang X]` có thể lệch sang mục kế tiếp, làm giảm độ chính xác khi tra cứu theo đề mục.
- **Cách khắc phục:** Thay vì chạy `detect_section()` ở cấp trang, thực hiện phân tích dòng/khối (PyMuPDF `get_text("blocks")` để đọc đúng thứ tự 2 cột), duy trì biến `active_section` cập nhật theo từng đoạn văn bản trước khi đưa vào `build_chunks()`, nhờ đó mỗi chunk mang đúng section nơi nó thực sự xuất hiện.

---

### Câu 3. Về lựa chọn `Recursive Chunking` (`chunk_size=800, overlap=120`) và phép đo độ dài
**Câu hỏi:** Tại sao bạn chọn `chunk_size = 800` **ký tự** chứ không phải **token**, trong khi mô hình embedding (`paraphrase-multilingual-MiniLM-L12-v2`) và LLM đều giới hạn theo token? Ngoài ra, vì sao trong hàm `recursive_split()` bạn phải tách `effective_body = chunk_size - overlap` trước rồi mới ghép `_extract_word_safe_prefix()` ở tầng ngoài cùng, thay vì thêm overlap ngay trong vòng đệ quy?

**Gợi ý trả lời:**
- **Lý do dùng ký tự (`800` chars) và liên hệ với token:**
  - Với văn bản học thuật Anh–Việt, 1 token trung bình khoảng 4 ký tự (hoặc ~1.33 token/từ). `800` ký tự tương đương khoảng `140–180` từ (~`180–240` tokens), nằm trong ngưỡng an toàn vừa đủ chứa 1–2 đoạn văn ngắn trọn vẹn ý mà không quá phình context của LLM (`5` chunks × ~`200` tokens ≈ `1.000` tokens).
  - Dùng độ dài ký tự `len(text)` giúp tốc độ chunking cực nhanh (`O(N)`), không phụ thuộc tokenizer của từng model LLM/embedding khác nhau (giống cách thiết kế `RecursiveCharacterTextSplitter` trong bài giảng Buổi 4). Tuy nhiên, nhược điểm là nếu dùng `paraphrase-multilingual-MiniLM-L12-v2` (giới hạn `max_seq_length = 128` tokens), phần cuối của chunk 800 ký tự có thể bị cắt bớt khi encode.
- **Lý do tách `effective_body` và chỉ gắn overlap ở tầng ngoài cùng (`src/chunker.py`):**
  1. Nếu gắn overlap ở **bên trong** hàm đệ quy `_recursive_split_no_overlap`, mỗi lần tách sâu xuống separator cấp thấp hơn (từ `\n\n` xuống `\n` rồi `. `), overlap sẽ bị nhân bản nhiều lần gây phình kích thước và lặp nội dung dư thừa.
  2. Giảm phần thân xuống `effective_body = chunk_size - overlap = 680` đảm bảo sau khi cộng thêm tối đa `120` ký tự overlap từ chunk trước, tổng kích thước chunk không vượt quá `chunk_size` (`800`).
  3. Dùng `_extract_word_safe_prefix()` tìm khoảng trắng đầu tiên trong phần đuôi giúp overlap không cắt ngang giữa một từ (khác với cắt cứng `[-overlap:]`), bảo toàn token cho cả BM25 và embedding.

---

## Nhóm 2: Toán học & Cơ chế Truy xuất Lai (`src/retriever.py`)

### Câu 4. Nghịch lý số liệu giữa `Keyword (BM25)` và `Hybrid (RRF)` trong Bảng 4.3
**Câu hỏi:** Nhìn vào kết quả thực nghiệm trên tập Recursive Chunks: `Keyword (BM25)` đơn lẻ đạt `Precision@3 = 0.4889` và `nDCG@3 = 0.5939`, **cao hơn** `Hybrid (RRF)` (`Precision@3 = 0.4444`, `nDCG@3 = 0.5578`), trong khi `Hybrid` lại vượt trội về `Hit@3` (`0.8667` vs `0.8000`) và `MRR` (`0.7111` vs `0.6333`). Bạn giải thích hiện tượng này như thế nào về mặt bản chất thuật toán? Khi nào nên ưu tiên `Hit@3 / MRR` thay vì `Precision@3 / nDCG@3` cho bài toán RAG?

**Gợi ý trả lời:**
- **Giải thích bản chất:**
  - Tập kiểm thử `test_cases.json` có nhiều câu hỏi chứa thuật ngữ chuyên ngành tiếng Anh trùng khớp nguyên văn với bài báo (ví dụ `UniNER-7B`, `RoBERTa`, `GLUE`, `LoRA`, `RAG-Sequence`, `CrossNER`). Với những câu này, BM25 đưa được nhiều chunk trên trang đúng vào cùng Top-3, kéo `Precision@3` và `nDCG@3` trung bình của BM25 lên cao.
  - Tuy nhiên, với các câu diễn đạt lại theo ngữ nghĩa hoặc ít từ khóa trùng khớp, BM25 bị trượt hoàn toàn (`Hit@3` chỉ đạt `0.8000` — trượt 3/15 câu), trong khi nhánh Semantic (FAISS) kéo lại được tài liệu đúng cho các câu đó. Khi RRF hợp nhất cả hai danh sách Top-8, số câu hỏi tìm được ít nhất 1 nguồn đúng tăng từ 12/15 (`0.8000`) lên **13/15 (`0.8667`)** và đẩy nguồn đúng đầu tiên lên vị trí cao hơn (`MRR = 0.7111` so với `0.6333`), đổi lại một số vị trí Top-2/Top-3 nhường chỗ cho ứng viên từ Semantic làm `Precision@3` giảm nhẹ.
- **Tại sao RAG ưu tiên `Hit@3` và `MRR`:**
  - Trong RAG, LLM chỉ cần **ít nhất 1 chunk chứa đúng thông tin** nằm trong Top-K context là có thể trả lời chính xác (`Hit@K` cao giảm tỷ lệ bỏ sót/trả lời "không biết"), và `MRR` cao giúp chunk đúng đứng ở đầu context (hạn chế hiệu ứng *"Lost in the Middle"* của LLM). Vì vậy, Hybrid Search là lựa chọn ổn định và tối ưu hơn cho hệ thống RAG thực tế.

---

### Câu 5. Vấn đề truy vấn xuyên ngôn ngữ (Cross-lingual Retrieval) với BM25
**Câu hỏi:** Bộ 15 câu hỏi kiểm thử của bạn viết bằng **tiếng Việt**, trong khi toàn bộ 4 tài liệu PDF trong kho lại viết bằng **tiếng Anh**. Tại sao BM25 (`simple_tokenize`) vẫn hoạt động khá tốt trên bộ test này, và trong trường hợp câu hỏi tiếng Việt **không chứa bất kỳ thuật ngữ tiếng Anh nào** (thuần Việt), nhánh BM25 sẽ gặp vấn đề gì? Lúc đó trọng số `1 / (60 + rank)` trong RRF sẽ hành xử ra sao?

**Gợi ý trả lời:**
- **Vì sao BM25 vẫn chạy tốt trên bộ test hiện tại:** Trong nghiên cứu khoa học (đặc biệt ngành AI/NLP), câu hỏi của người dùng Việt Nam hầu như luôn giữ nguyên thuật ngữ tiếng Anh, tên mô hình và tham số (`UniNER-7B`, `LoRA`, `alpha`, `RAG-Sequence`, `RAG-Token`, `negative sampling`, `backbone`, `inference latency`). `simple_tokenize()` trích xuất các token `\w+` nên bắt chính xác các từ khóa tiếng Anh này với điểm IDF rất cao.
- **Khi câu hỏi hoàn toàn thuần Việt (không trùng từ khóa tiếng Anh):**
  - Tất cả chunk tiếng Anh sẽ có `bm25_scores[idx] == 0.0`.
  - Nhờ cơ chế lọc `if score <= 0.0: break` trong `src/retriever.py`, `bm25_ranked` trả về danh sách **rỗng** `[]` (tránh tình trạng các chunk ngẫu nhiên có score = 0 vẫn được cộng điểm RRF).
  - Khi đó, phép hợp nhất RRF tự động suy biến một cách an toàn về thuần nhánh Semantic Search (`FAISS` đa ngôn ngữ), đảm bảo `paraphrase-multilingual-MiniLM-L12-v2` vẫn ánh xạ được ngữ nghĩa Việt ↔ Anh.
- **Cải tiến đề xuất:** Dịch hoặc mở rộng truy vấn (Query Translation / Query Expansion sang tiếng Anh song song) trước khi đưa vào BM25.

---

### Câu 6. Lý do `Semantic Search (FAISS)` đơn lẻ đạt kết quả thấp (`Hit@3 = 0.6000`)
**Câu hỏi:** `paraphrase-multilingual-MiniLM-L12-v2` có giới hạn ngữ cảnh khoảng 128 token (~400–500 ký tự), trong khi chunk của bạn dài trung bình `634` ký tự (~150–200 từ). Theo bạn, hiện tượng cắt cụt token đầu vào (truncation) ở mô hình embedding và không gian 384 chiều đóng góp ra sao vào việc sụt giảm độ chính xác của nhánh Semantic?

**Gợi ý trả lời:**
- **Tác động của Truncation:** Khi chunk dài `634–800` ký tự được đưa vào `paraphrase-multilingual-MiniLM-L12-v2` (`max_seq_length = 128`), khoảng 25–40% phần cuối của chunk bị cắt bỏ trước khi pooling. Nếu thông tin/số liệu quan trọng nằm ở nửa sau của chunk, vector embedding sẽ **không biểu diễn** được thông tin đó (trong khi BM25 vẫn đánh chỉ mục toàn bộ 100% văn bản của chunk!).
- **Tác động của dung lượng vector & đa ngôn ngữ:** Mô hình nhẹ 384 chiều tối ưu cho sự tương đồng câu ngắn đa ngôn ngữ (paraphrase), chưa mạnh bằng các mô hình chuyên biệt cho retrieval văn bản dài như `BAAI/bge-m3` (8192 tokens, 1024 chiều) hay `intfloat/multilingual-e5-large` (512 tokens).
- **Hướng khắc phục:** Giảm `chunk_size` xuống ~`450–500` ký tự nếu giữ `MiniLM-L12-v2`, hoặc nâng cấp embedding model lên `BAAI/bge-m3` / `multilingual-e5-base` (hỗ trợ 512–8192 tokens).

---

### Câu 7. Tham số `rrf_k = 60` và `candidate_n = 8`
**Câu hỏi:** Về mặt toán học của công thức $RRF(d) = \sum \frac{1}{k + \text{rank}_r(d)}$, chuyện gì xảy ra nếu bạn giảm $k$ xuống `5` hoặc tăng $k$ lên `200`? Tại sao bạn đặt `candidate_n = 8` mà không đặt `candidate_n = 50`?

**Gợi ý trả lời:**
- **Ảnh hưởng của $k$:**
  - Nếu $k$ nhỏ (vd `k = 5`): tỉ số giữa hạng 1 ($\frac{1}{6} = 0.167$) và hạng 5 ($\frac{1}{10} = 0.100$) chênh lệch rất lớn — các kết quả đứng đầu của **một** nhánh đơn lẻ sẽ áp đảo tuyệt đối, làm giảm hiệu quả đồng thuận giữa 2 nhánh.
  - Nếu $k$ quá lớn (vd `k = 200`): $\frac{1}{201} \approx 0.00498$ và $\frac{1}{208} \approx 0.00481$ gần như bằng nhau — thứ hạng bị san phẳng, chunk đứng hạng 8 gần như có trọng số ngang chunk đứng hạng 1, chỉ ưu tiên sự xuất hiện kép.
  - `rrf_k = 60` là hằng số kinh điển được chứng minh thực nghiệm (Cormack et al., 2009) giúp cân bằng mượt mà giữa việc thưởng cho Top-1/Top-2 và thưởng cho các chunk xuất hiện ở cả hai nhánh.
- **Lý do chọn `candidate_n = 8`:** Phù hợp với cấu hình tham khảo trong đề tài (`BM25 Top-8 + FAISS Top-8 → RRF → Top-3 hoặc Top-5`). Nếu lấy `candidate_n = 50`, các chunk ở tận hạng 40–50 (ít liên quan) của cả hai nhánh vẫn có thể cộng điểm để chen vào Top-5 nếu các chunk đầu không trùng nhau. Ngoài ra, tập ứng viên nhỏ (`8`) giữ độ trễ tìm kiếm thấp (~`30–40 ms`).

---

## Nhóm 3: Sinh câu trả lời, Prompting & Kiểm chứng Trích dẫn (`src/rag_engine.py`)

### Câu 8. Giới hạn của hàm kiểm tra tự động `check_citation_grounding()`
**Câu hỏi:** Hàm `check_citation_grounding()` kiểm tra xem `[Authors, Year, ..., trang X]` có khớp với một chunk nằm trong Top-K đã truy xuất hay không, và báo cáo `Avg_Citation_Grounding_Rate = 1.0`. Điều này có đồng nghĩa rằng **nội dung khẳng định trước dấu ngoặc trích dẫn thực sự nằm trong trang X đó** không? Hãy chỉ ra một kịch bản mà `Citation Grounding Rate` đạt `1.0` nhưng câu trả lời vẫn sai sự thật.

**Gợi ý trả lời:**
- **Không đồng nghĩa hoàn toàn.** `check_citation_grounding()` mới chỉ kiểm tra **tính hợp lệ về mặt siêu dữ liệu (structural/metadata grounding)**: trích dẫn có trỏ tới đúng `(tác giả, năm, số trang)` đã nằm trong Top-K hay không — tức là ngăn chặn lỗi **bịa nguồn không có trong context**.
- **Kịch bản sai sự thật dù Grounding = 1.0:** Giả sử Context có `[Nguồn 1: Zhou et al., 2024, trang 7]` và `[Nguồn 2: Hu et al., 2022, trang 4]`. Nếu LLM gán nhầm thông tin của `LoRA` vào `[Zhou et al., 2024, trang 7]`, hoặc bịa một con số không có ở trang 7 nhưng vẫn gắn thẻ `[Zhou et al., 2024, trang 7]`, thì `check_citation_grounding()` vẫn chấm `1.0` vì `Zhou et al.` và `trang 7` có mặt trong context!
- **Lý do kết hợp 2 tầng đánh giá:** Chính vì giới hạn đó mà đồ án phải kết hợp thêm **`judge_rag_answer()`** (kiểm tra *entailment* ngữ nghĩa: khẳng định có thực sự được hỗ trợ bởi nội dung văn bản của trang được trích dẫn hay không — đạt `Citation Correctness = 4.67/5` và `All Citations Supported Rate = 1.0` trên các câu đã chấm).

---

### Câu 9. Phân tích ca `KW-05` (từ chối trả lời dù có thông tin liên quan một phần)
**Câu hỏi:** Ở câu `KW-05` (*điểm F1 trên Table 3 out-of-domain*), LLM từ chối trả lời với lý do không có Table 3 và bị LLM Judge chấm `Correctness = 2/5` vì Nguồn 1 (trang 7) có nhắc `41.7%` và `43.4%`. Theo bạn, đây là **lỗi của LLM**, **lỗi của Retrieval**, hay **lỗi của LLM Judge**?

**Gợi ý trả lời:**
- Đây thực chất là sự kết hợp giữa **lỗi của Retrieval** và **lỗi nhận định của LLM Judge**:
  1. **Lỗi Retrieval:** Trong `paper_ner.pdf`, Table 3 (out-of-domain trên 7 tập dữ liệu của Wang et al., với F1 trung bình `53.4` và `55.6`) nằm ở **trang 8**, nhưng chunk ở trang 8 lọt vào Top-2 lại là phần *Analysis / Negative sampling* chứ không chứa Table 3; trong khi trang 7 (đứng Top-1) là kết quả trên **toàn bộ 43 datasets** (`41.7%` và `43.4%`), không phải Table 3!
  2. **Hành vi của LLM là ĐÚNG:** LLM sinh câu trả lời đã đọc kỹ và phát hiện ngữ cảnh không có số liệu của *Table 3 out-of-domain* nên từ chối trả lời đúng theo Quy tắc số 2 của `SYSTEM_PROMPT`.
  3. **LLM Judge chấm nhầm:** Giám khảo tự động lại nhầm lẫn con số `41.7%` / `43.4%` ở trang 7 là đáp án của Table 3 nên trừ điểm `Correctness = 2/5`. Điều này cho thấy nhược điểm của LLM-as-a-judge khi thiếu *ground-truth reference answer* đối chiếu.

---

### Câu 10. Cơ chế `FALLBACK_MODEL_POOL` và tính nhất quán thực nghiệm
**Câu hỏi:** Trong phiên đánh giá `--eval-llm`, hệ thống đã xoay vòng giữa `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `gemma-4-26b-a4b-it` và `gemma-4-31b-it`. Từ góc độ phương pháp luận nghiên cứu thực nghiệm, việc dùng **nhiều mô hình LLM khác nhau** trong cùng một lần đo có ảnh hưởng đến tính nhất quán (reproducibility & fairness) của kết quả đánh giá hay không?

**Gợi ý trả lời:**
- **Có ảnh hưởng về mặt khoa học thực nghiệm:** Để so sánh công bằng (fair comparison) giữa các chiến lược (ví dụ Recursive vs Fixed-size) hoặc công bố số liệu benchmark chuẩn, toàn bộ tập test phải được chạy trên **cùng một mô hình LLM cố định**, cùng `temperature` và cùng prompt. Việc xoay vòng nhiều model có năng lực khác nhau (`flash-lite` vs `gemma-4-31b`) chỉ là giải pháp kỹ thuật (engineering resilience) để hệ thống **không sập** khi dùng tài khoản Free Tier bị giới hạn 20 requests/ngày/model.
- **Giải pháp chuẩn hóa khi nghiệm thu:** Khi cần báo cáo chuẩn khoa học, sử dụng API trả phí hoặc chạy tách theo ngày/từng lô nhỏ trên một model duy nhất (như `gemini-3.8-flash`), và luôn ghi rõ trường `model_used` trên từng test case (điều mà `eval/results_recursive.json` đã ghi nhận minh bạch).

---

## Nhóm 4: Tư duy Thực nghiệm & Phân tích Lỗi (`eval/evaluate.py`)

### Câu 11. Độ lệch của `Precision@3` cấp trang và giá trị `nDCG@3 = 1.307` ở `KW-03`
**Câu hỏi:** Trong `is_relevant()`, bạn xác định chunk đúng dựa trên cặp `(source, page)` nằm trong `ground_truth`. Điều này làm sai lệch `Precision@3` theo hướng nào, và tại sao ở câu `KW-03` chỉ số `nDCG@3` trong log lại lên tới `1.307` (lớn hơn `1.0`)?

**Gợi ý trả lời:**
- **Độ lệch của đánh giá cấp trang (Page-level Ground Truth):** Vì gán nhãn đúng theo trang thay vì theo `chunk_id` hoặc đoạn văn cụ thể, nhiều chunk nằm trên cùng một trang đúng đều được tính là `relevant = True` ngay cả khi chunk đó chỉ chứa phần văn bản phụ trên trang (làm `Precision@3` có xu hướng **lạc quan hơn** thực tế ở cấp đoạn).
- **Giải thích toán học vì sao `nDCG@3 = 1.307` tại `KW-03` (`eval/evaluate.py` dòng 30–34):**
  - Ground truth của `KW-03` có `2` trang (`[2, 3]`), nên `total_gt_units = 2` và `ideal_hits = min(k=3, 2) = 2`.
  - Do đó `IDCG` chỉ cộng 2 số hạng: $\text{IDCG} = \frac{1}{\log_2(2)} + \frac{1}{\log_2(3)} = 1 + 0.6309 = 1.6309$.
  - Trong khi đó, cả 3 chunk Top-3 đều rơi vào trang 3 nên `rel_flags = [True, True, True]`, làm $\text{DCG} = \frac{1}{\log_2(2)} + \frac{1}{\log_2(3)} + \frac{1}{\log_2(4)} = 2.1309$.
  - Kết quả: $\text{nDCG@3} = \frac{2.1309}{1.6309} = 1.3066 \approx 1.307 > 1.0$.
- **Cách sửa triệt để:** Hoặc tính `ideal_hits = min(k, sum(rel_flags))` / dùng `min(k, total_relevant_chunks_in_corpus)` làm chuẩn hóa `IDCG`, hoặc loại trùng lặp theo `(source, page)` trước khi tính `DCG` và `Precision@3` để đảm bảo `nDCG@3` luôn nằm trong $[0, 1]$.

---

### Câu 12. Nguyên nhân thất bại của `SYN-02`, `SYN-04` và hướng giải quyết Multi-hop RAG
**Câu hỏi:** Tại sao khi đưa thêm cuốn `Big-data-concepts-technology-and-architecture.pdf` (371 trang) vào corpus, chất lượng truy xuất của `SYN-04` bị kéo xuống? Với câu hỏi so sánh 2 bài báo (`SYN-02`: *UniversalNER vs LoRA*), tại sao truy vấn 1 lần trên toàn bộ vector store thường chỉ thu về chunk của 1 bài báo? Bạn đề xuất giải thuật nào để giải quyết bài toán Multi-hop / Comparative RAG?

**Gợi ý trả lời:**
- **Nhiễu từ corpus lớn (`SYN-04`):** Cuốn sách 371 trang chiếm tới ~1.000 chunk trên tổng số 1.431 chunk (~70% toàn kho). Các từ khóa phổ biến như *"bộ nhớ" (memory)*, *"chi phí" (cost)*, *"suy luận / thời gian chạy"* xuất hiện dày đặc trong các chương về xử lý luồng dữ liệu (trang 99, 269) nên dễ chiếm chỗ trong Top-8 ứng viên và đẩy chunk từ các bài báo chuyên sâu (30–60 trang) ra khỏi Top-3.
- **Lệch nguồn ở câu so sánh (`SYN-02`):** Một câu hỏi chứa tên 2 thực thể (`UniversalNER` + `LoRA`) nhưng lại mô tả chi tiết cụm từ *"targeted distillation"*, *"mục tiêu huấn luyện"* gần với văn phong phần Abstract/Benchmark của `paper_ner.pdf`, dẫn đến cả Top-3 chunk đều thuộc về `paper_ner.pdf` mà thiếu hoàn toàn `paper_lora.pdf`.
- **Giải thuật khắc phục (Comparative / Multi-hop RAG):**
  1. **Query Decomposition (Phân rã câu hỏi):** Dùng LLM tách câu hỏi so sánh thành các câu truy vấn con độc lập theo từng đối tượng/tài liệu (Query 1: *Mục tiêu & phạm vi cập nhật tham số của UniversalNER*; Query 2: *Mục tiêu & phạm vi cập nhật tham số của LoRA*).
  2. **Per-Source / Balanced Retrieval (Lấy mẫu cân bằng theo nguồn):** Khi truy vấn toàn corpus với câu hỏi so sánh, truy xuất Top-2/Top-3 từ **mỗi** tài liệu liên quan (hoặc dùng `selected_sources`) trước khi tổng hợp, đảm bảo không tài liệu nào bị bỏ sót.

---

## Nhóm 5: Thiết kế Hệ thống & Triển khai Thực tế (`app.py`)

### Câu 13. Hiệu năng lập chỉ mục và lưu trữ bền vững (`@st.cache_resource`)
**Câu hỏi:** Hiện nay mỗi lần khởi động ứng dụng hoặc upload thêm 1 file PDF mới, hàm `init_pipeline()` gọi `st.cache_resource.clear()` và tính lại embedding + xây lại toàn bộ FAISS/BM25 index cho **tất cả** các file PDF trong `data/pdfs/`. Nếu kho tài liệu tăng lên 100 bài báo (~3.000 trang), thiết kế hiện tại sẽ gặp nút cổ chai nào? Bạn sẽ cải tiến cơ chế lập chỉ mục tăng dần (incremental indexing) và lưu trữ bền vững (persistence) ra sao?

**Gợi ý trả lời:**
- **Nút cổ chai:** Tính toán embedding trên CPU cho 3.000 trang (~20.000+ chunks) mỗi lần khởi động hoặc upload 1 file mới sẽ mất hàng chục phút và tiêu tốn RAM lớn, làm trải nghiệm người dùng bị treo (blocking).
- **Cơ chế cải tiến (Incremental Indexing & Persistence):**
  1. **Lưu trữ xuống đĩa:** Lưu chỉ mục FAISS bằng `faiss.write_index()`, dữ liệu chunk/metadata dưới dạng `.jsonl` hoặc SQLite/Parquet, và từ điển token BM25 hoặc thư mục lưu trữ vector chuyên dụng (như Chroma/Qdrant/Milvus).
  2. **Chỉ mục tăng dần theo Hash:** Tính `SHA-256` cho từng file PDF. Khi upload file mới hoặc khởi động lại, chỉ trích xuất và encode **những file chưa có hoặc có hash thay đổi**, sau đó nối vector mới vào FAISS index (`index.add()`) và cập nhật tập chunks thay vì xử lý lại từ đầu.

---

### Câu 14. An toàn khóa API và quản lý trạng thái người dùng (`st.session_state`)
**Câu hỏi:** Bạn cho phép lưu `GEMINI_API_KEY` trực tiếp trong biến code ở `src/rag_engine.py` hoặc `.streamlit/secrets.toml`. Nếu ứng dụng này được đóng gói để triển khai cho một nhóm nghiên cứu nhiều người dùng đồng thời trên mạng nội bộ, thiết kế đọc key và lưu `st.session_state.notebook` hiện tại có rủi ro bảo mật và đồng bộ dữ liệu nào?

**Gợi ý trả lời:**
- **Rủi ro bảo mật API Key:**
  - Việc hỗ trợ `GEMINI_API_KEY = "..."` trong code nguồn (`src/rag_engine.py`) chỉ phù hợp demo cục bộ cá nhân; nếu đẩy lên kho lưu trữ chung (Git) rất dễ lộ khóa API. Khi triển khai thực tế cần gỡ bỏ hoàn toàn key trong file `.py` và chỉ dùng biến môi trường máy chủ hoặc `st.secrets` (kèm kiểm soát quyền truy cập).
  - Nếu cho phép nhiều người dùng dùng chung một key hệ thống, cần thêm cơ chế xác thực người dùng (`st.login` / OIDC) và giới hạn tần suất (rate limiting) theo phiên để tránh một người dùng làm cạn quota của cả nhóm.
- **Rủi ro dữ liệu Notebook & File Upload:**
  - `st.session_state.notebook` lưu trên RAM theo phiên trình duyệt: khi người dùng đóng tab hoặc server khởi động lại, toàn bộ ghi chú sẽ mất nếu chưa bấm tải `.md`. Nên lưu Notebook vào CSDL (SQLite/PostgreSQL) gắn theo `user_id`.
  - Việc ghi file upload trực tiếp vào chung thư mục `data/pdfs/` dẫn đến tài liệu của người dùng A bị trộn vào corpus của người dùng B (và tên file trùng nhau có thể ghi đè nhau); cần phân tách workspace/collection theo từng người dùng hoặc từng dự án nghiên cứu.

---

### Câu 15. Câu hỏi tổng kết (Tư duy phản biện)
**Câu hỏi:** Nếu chỉ được phép giữ lại **một** cải tiến quan trọng nhất để nâng `Precision@3` của chiến lược `Recursive + Hybrid` từ `0.4444` lên trên `0.70` mà không được thay đổi bộ 15 câu hỏi kiểm thử, bạn sẽ chọn can thiệp ở khâu nào (Preprocessing, Chunking, Embedding, Reranking hay Query Rewriting) và chứng minh bằng lập luận kỹ thuật?

**Gợi ý trả lời:**
- **Lựa chọn hiệu quả nhất (1 điểm chạm tác động mạnh nhất): Kết hợp Two-stage Retrieval với Cross-Encoder Reranking (hoặc nâng cấp Embedding sang mô hình dài + Reranker đa ngôn ngữ như `BAAI/bge-reranker-v2-m3`) sau bước Hybrid RRF.**
- **Lập luận kỹ thuật:**
  1. Qua số liệu thực nghiệm, chiến lược hiện tại đã đạt **`Hit@3 = 0.8667`** (tức hầu hết câu hỏi đã có chunk đúng nằm trong ứng viên Top-8 của BM25/FAISS trước khi cắt xuống Top-3!). Vấn đề khiến `Precision@3` chỉ đạt `0.4444` không phải vì không tìm thấy tài liệu, mà là do **xếp hạng (ranking)** chưa phân biệt tốt giữa đoạn văn thực sự trả lời câu hỏi và đoạn văn chỉ chứa trùng từ khóa (như `ABSTRACT` hay mục khác cùng bài báo, hoặc trang nhiễu của cuốn sách 371 trang).
  2. Bi-encoder (FAISS) nén cả chunk thành 1 vector nên mất tương tác chi tiết giữa từng từ của câu hỏi và từng từ của chunk; BM25 chỉ đếm tần suất từ. Một **Cross-Encoder Reranker** đọc đồng thời `[Query, Chunk]` qua cơ chế Cross-Attention trên Top-20 ứng viên RRF rồi chọn lại Top-3 sẽ loại bỏ ngay các chunk nhiễu (như `Big-data` p.99/p.269 ở `SYN-04` hay `ABSTRACT` ở `SYN-02`), đẩy mạnh cả `Precision@3` và `MRR` mà không cần sửa lại quy trình chunking hay PDF ingestion.
  3. *(Điểm cộng mở rộng)* Nếu xét riêng các câu đa nguồn (`SYN-01..SYN-05`), kết hợp thêm bước **Query Decomposition** sẽ giải quyết triệt để các câu so sánh bị lệch về 1 bài báo.
