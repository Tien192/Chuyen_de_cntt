import re
import numpy as np


def fixed_size_split(text: str, chunk_size: int = 800, overlap: int = 120) -> list[dict]:
    """Chiến lược 1 (Baseline): Cắt văn bản theo độ dài ký tự cố định kèm vị trí start/end."""
    if chunk_size <= 0:
        raise ValueError("chunk_size phải lớn hơn 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap phải >= 0 và nhỏ hơn chunk_size")
    if not text.strip():
        return []

    chunks = []
    start = 0
    step = chunk_size - overlap
    while start < len(text):
        end = min(start + chunk_size, len(text))
        piece = text[start:end].strip()
        if piece:
            chunks.append({"text": piece, "start_char": start, "end_char": end - 1})
        if end == len(text):
            break
        start += step
    return chunks


def _recursive_split_no_overlap(
    text: str,
    chunk_size: int = 800,
    separators: tuple = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    """Tách đệ quy ưu tiên giữ nguyên đoạn văn, dòng và câu (chưa gắn overlap)."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    sep = separators[-1]
    for s in separators:
        if s == "" or s in cleaned:
            sep = s
            break

    splits = cleaned.split(sep) if sep else list(cleaned)
    chunks, current = [], ""

    for part in splits:
        part_stripped = part.strip() if sep else part
        if not part_stripped:
            continue
        piece = f"{current}{sep}{part_stripped}" if current else part_stripped
        if len(piece) <= chunk_size:
            current = piece
        else:
            if current:
                chunks.append(current.strip())
            if len(part_stripped) > chunk_size and len(separators) > 1:
                chunks.extend(_recursive_split_no_overlap(part_stripped, chunk_size, separators[1:]))
                current = ""
            else:
                current = part_stripped

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _extract_word_safe_prefix(prev_chunk: str, overlap: int) -> str:
    """Lấy phần đuôi có độ dài tối đa `overlap` ký tự nhưng không cắt giữa từ."""
    if overlap <= 0 or not prev_chunk:
        return ""
    if len(prev_chunk) <= overlap:
        return prev_chunk
    tail = prev_chunk[-overlap:]
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        return tail[first_space + 1 :].strip()
    return tail.strip()


def recursive_split(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
    separators: tuple = ("\n\n", "\n", ". ", " ", ""),
) -> list[str]:
    """Chiến lược 2 (Chính): Cắt đệ quy giữ ranh giới đoạn/câu và gắn overlap một lần ở tầng ngoài."""
    effective_body = max(100, chunk_size - overlap) if overlap > 0 else chunk_size
    base_chunks = _recursive_split_no_overlap(text, chunk_size=effective_body, separators=separators)

    if overlap <= 0 or len(base_chunks) <= 1:
        return base_chunks

    overlapped = [base_chunks[0]]
    for i in range(1, len(base_chunks)):
        prefix = _extract_word_safe_prefix(base_chunks[i - 1], overlap)
        merged = f"{prefix} {base_chunks[i]}".strip() if prefix else base_chunks[i]
        overlapped.append(merged)
    return overlapped


def split_sentences(text: str) -> list[str]:
    """Tách văn bản thành các câu để phục vụ Semantic Chunking."""
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", normalized)
    return [s.strip() for s in sentences if s.strip()]


def semantic_split_pages(
    pages_data: list[dict],
    embedder,
    breakpoint_percentile: int = 80,
    min_chars: int = 250,
    max_chars: int = 900,
) -> list[tuple[dict, list[str]]]:
    """Chiến lược 3 (Semantic Chunking): Gom câu theo độ tương đồng ngữ nghĩa liên tiếp và ngưỡng percentile."""
    page_sentences_list = []
    all_sentences = []
    page_slices = []

    for page_item in pages_data:
        sents = split_sentences(page_item["text"])
        start_idx = len(all_sentences)
        all_sentences.extend(sents)
        end_idx = len(all_sentences)
        page_sentences_list.append((page_item, sents))
        page_slices.append((start_idx, end_idx))

    if not all_sentences:
        return [(p, []) for p in pages_data]

    all_embeddings = embedder.encode(
        all_sentences,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    results = []
    for (page_item, sents), (start_idx, end_idx) in zip(page_sentences_list, page_slices):
        if not sents:
            results.append((page_item, []))
            continue
        if len(sents) == 1:
            results.append((page_item, [sents[0]]))
            continue

        page_embs = all_embeddings[start_idx:end_idx]
        # Embedding đã chuẩn hóa nên tích vô hướng chính là cosine similarity
        similarities = np.sum(page_embs[:-1] * page_embs[1:], axis=1)
        distances = 1.0 - similarities
        distance_threshold = float(np.percentile(distances, breakpoint_percentile))

        page_chunks = []
        current_sentences = [sents[0]]

        for i, dist in enumerate(distances):
            next_sentence = sents[i + 1]
            current_text = " ".join(current_sentences)
            candidate_text = f"{current_text} {next_sentence}"

            topic_changed = dist > distance_threshold and len(current_text) >= min_chars
            chunk_too_long = len(candidate_text) > max_chars

            if topic_changed or chunk_too_long:
                page_chunks.append(current_text)
                current_sentences = [next_sentence]
            else:
                current_sentences.append(next_sentence)

        if current_sentences:
            page_chunks.append(" ".join(current_sentences))

        results.append((page_item, page_chunks))

    return results


def chunk_statistics(chunks: list[dict], strategy_name: str | None = None) -> dict:
    """Thống kê số lượng và phân bố độ dài ký tự của tập chunk (Buổi 4)."""
    if not chunks:
        return {
            "Strategy": strategy_name or "N/A",
            "Number of chunks": 0,
            "Minimum length": 0,
            "Average length": 0.0,
            "Median length": 0.0,
            "Maximum length": 0,
        }
    lengths = [len(c["text"]) for c in chunks]
    return {
        "Strategy": strategy_name or chunks[0].get("strategy", "unknown"),
        "Number of chunks": len(chunks),
        "Minimum length": int(np.min(lengths)),
        "Average length": round(float(np.mean(lengths)), 2),
        "Median length": round(float(np.median(lengths)), 2),
        "Maximum length": int(np.max(lengths)),
    }


def build_chunks(
    pages_data: list[dict],
    strategy: str = "recursive",
    chunk_size: int = 800,
    overlap: int = 120,
    breakpoint_percentile: int = 80,
    min_chars: int = 250,
    max_chars: int = 900,
    embedder=None,
) -> list[dict]:
    """Tạo danh sách chunk chuẩn hóa metadata và đánh số chunk_id thống nhất cho 3 chiến lược."""
    if strategy not in ("recursive", "fixed", "semantic"):
        raise ValueError("Strategy phải là 'recursive', 'fixed' hoặc 'semantic'")

    all_chunks = []
    chunk_id = 0

    if strategy == "semantic":
        if embedder is None:
            from sentence_transformers import SentenceTransformer

            embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        grouped = semantic_split_pages(
            pages_data,
            embedder=embedder,
            breakpoint_percentile=breakpoint_percentile,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        for page_item, pieces in grouped:
            for piece in pieces:
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": piece,
                        "source": page_item["source"],
                        "page": page_item["page"],
                        "section": page_item["section"],
                        "strategy": "semantic",
                        "breakpoint_percentile": breakpoint_percentile,
                        "min_chars": min_chars,
                        "max_chars": max_chars,
                        "title": page_item["title"],
                        "authors": page_item["authors"],
                        "year": page_item["year"],
                        "venue": page_item["venue"],
                        "document_type": page_item["document_type"],
                        "doi_url": page_item["doi_url"],
                    }
                )
                chunk_id += 1
        return all_chunks

    for page_item in pages_data:
        text = page_item["text"]
        if strategy == "recursive":
            pieces = recursive_split(text, chunk_size, overlap)
            for piece in pieces:
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": piece,
                        "source": page_item["source"],
                        "page": page_item["page"],
                        "section": page_item["section"],
                        "strategy": "recursive",
                        "title": page_item["title"],
                        "authors": page_item["authors"],
                        "year": page_item["year"],
                        "venue": page_item["venue"],
                        "document_type": page_item["document_type"],
                        "doi_url": page_item["doi_url"],
                    }
                )
                chunk_id += 1
        else:
            fixed_pieces = fixed_size_split(text, chunk_size, overlap)
            for item in fixed_pieces:
                all_chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "text": item["text"],
                        "source": page_item["source"],
                        "page": page_item["page"],
                        "section": page_item["section"],
                        "strategy": "fixed",
                        "start_char": item["start_char"],
                        "end_char": item["end_char"],
                        "title": page_item["title"],
                        "authors": page_item["authors"],
                        "year": page_item["year"],
                        "venue": page_item["venue"],
                        "document_type": page_item["document_type"],
                        "doi_url": page_item["doi_url"],
                    }
                )
                chunk_id += 1

    return all_chunks
