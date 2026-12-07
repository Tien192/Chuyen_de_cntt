# Báo cáo Đánh giá Hệ thống Hybrid RAG (Trợ lý Nghiên cứu Đa Tài Liệu)

## 1. Cấu hình Retrieval & Chunking
- **Phương án Retrieval (Mục 3.3)**: Hybrid Search — kết hợp Semantic Search (`FAISS IndexFlatIP`, cosine similarity) và Keyword Search (`BM25Okapi`) trên cùng tập chunk và cùng hệ thống `chunk_id`.
- **Embedding Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Reciprocal Rank Fusion (RRF)**: `BM25 Top-8` + `FAISS Top-8` → RRF (`rrf_k=60`) → chọn `Top-3` (eval) / `Top-5` (UI).
- **Chiến lược Chunking**: `recursive` (chiến lược chính được chọn, `chunk_size=800`, `overlap=120`) đối chiếu với `fixed` (baseline theo mục 6.3).

## 2. Kết quả định lượng theo Chiến lược Chunking (Hybrid Search, K=3)
| Chiến lược | Tổng Chunks | Độ dài TB | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 | Latency (ms) | Context Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `recursive` | 1431 | 634.41 | 0.4444 | 0.5078 | 0.8667 | 0.7111 | 0.5578 | 29.0 | 582.3 |
| `fixed` | 1314 | 689.51 | 0.4 | 0.4333 | 0.8 | 0.6111 | 0.4796 | 38.36 | 589.7 |

## 3. Lý do chọn Hybrid Search (Đối chiếu BM25 vs FAISS vs Hybrid RRF trên Recursive)
| Phương pháp | Precision@3 | Recall@3 | Hit@3 | MRR | nDCG@3 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `keyword` | 0.4889 | 0.55 | 0.8 | 0.6333 | 0.5939 | 8.71 |
| `semantic` | 0.3333 | 0.3022 | 0.6 | 0.4889 | 0.3844 | 27.78 |
| `hybrid` | 0.4444 | 0.5078 | 0.8667 | 0.7111 | 0.5578 | 43.03 |

## 4. Đánh giá Chất lượng Câu trả lời & Citation Correctness (LLM Judge)
| Chiến lược | Grounding Rate | Correctness (/5) | Completeness (/5) | Faithfulness (/5) | Citation Correctness (/5) | All Citations Supported |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `recursive` | 1.0 | 4.67 | 4.67 | 4.75 | 4.75 | 0.9167 |
| `fixed` | N/A | N/A | N/A | N/A | N/A | N/A |

## 5. Phân tích 03 trường hợp tiêu biểu
```json
{
  "best_case_recursive": {
    "id": "KW-03",
    "question": "Kiến trúc RAG của Lewis et al. sử dụng thành phần retriever và generator nào, với bao nhiêu tham số ở generator?",
    "P@3": 1.0,
    "R@3": 1.0,
    "MRR": 1.0,
    "retrieved": [
      {
        "chunk_id": 1329,
        "source": "paper_rag.pdf",
        "page": 3,
        "section": "2 Methods",
        "score": 0.03226,
        "relevant": true
      },
      {
        "chunk_id": 1332,
        "source": "paper_rag.pdf",
        "page": 3,
        "section": "2 Methods",
        "score": 0.03178,
        "relevant": true
      },
      {
        "chunk_id": 1327,
        "source": "paper_rag.pdf",
        "page": 3,
        "section": "2 Methods",
        "score": 0.03055,
        "relevant": true
      }
    ]
  },
  "weakest_or_failure_case_recursive": {
    "id": "SYN-02",
    "question": "So sánh phương pháp thích nghi mô hình của UniversalNER (targeted distillation) và LoRA về mục tiêu huấn luyện và phạm vi cập nhật tham số.",
    "P@3": 0.0,
    "R@3": 0.0,
    "MRR": 0.0,
    "retrieved": [
      {
        "chunk_id": 1206,
        "source": "paper_ner.pdf",
        "page": 1,
        "section": "ABSTRACT",
        "score": 0.03279,
        "relevant": false
      },
      {
        "chunk_id": 1237,
        "source": "paper_ner.pdf",
        "page": 5,
        "section": "4 UNIVERSAL NER BENCHMARK",
        "score": 0.032,
        "relevant": false
      },
      {
        "chunk_id": 1204,
        "source": "paper_ner.pdf",
        "page": 1,
        "section": "ABSTRACT",
        "score": 0.03125,
        "relevant": false
      }
    ]
  },
  "largest_strategy_difference": {
    "id": "SYN-02",
    "question": "So sánh phương pháp thích nghi mô hình của UniversalNER (targeted distillation) và LoRA về mục tiêu huấn luyện và phạm vi cập nhật tham số.",
    "recursive": {
      "P@3": 0.0,
      "R@3": 0.0,
      "MRR": 0.0
    },
    "fixed": {
      "P@3": 0.333,
      "R@3": 0.167,
      "MRR": 1.0
    }
  }
}
```
