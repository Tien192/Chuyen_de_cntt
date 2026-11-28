#Cau truc thu muc
research_assistant_rag/
├── data/
│   ├── pdfs/                  # Chứa tối thiểu 03 file PDF tài liệu nghiên cứu
│   └── metadata.json          # Khai báo metadata học thuật cho từng file PDF
├── src/
│   ├── pdf_processor.py       # Đọc PDF theo từng trang, làm sạch text & nhận diện section
│   ├── chunker.py             # Chiến lược Recursive (chính) & Fixed-size (baseline)
│   ├── retriever.py           # Hybrid Search (FAISS + BM25 + RRF) & lọc theo tài liệu
│   └── rag_engine.py          # Prompting ép bám nguồn, gắn citation & gọi LLM
├── eval/
│   ├── test_cases.json        # Bộ 15 câu hỏi kiểm thử (5 từ khóa, 5 ngữ nghĩa, 5 tổng hợp/so sánh)
│   └── evaluate.py            # Script đo Precision@3, Recall@3, Hit@3, MRR & so sánh Chunking
├── app.py                     # Giao diện Streamlit (Hỏi đáp, Upload, Lọc tài liệu, Notebook)
└── requirements.txt

#Cac buoc cai dat
#1. Cd vao thu muc research_assistant_rag

#2. Cai dat python v3.12
    + truong hop da cai python phien ban khac
    # 1. Thoát và xóa môi trường ảo Python 3.15 cũ
    deactivate
    Remove-Item -Recurse -Force .venv

    # 2. Cài Python 3.12 (bỏ qua bước này nếu gõ `py -0` đã thấy 3.12 hoặc 3.13)
    winget install Python.Python.3.12

3. Tao folder moi truong ao .venv trong thu muc: 
    py -3.12 -m venv .venv
4. Kich hoat va cai dat thu vien
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

5. Khoi chay app
    .\.venv\Scripts\Activate.ps1
    streamlit run app.py