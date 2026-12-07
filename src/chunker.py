import numpy as np


def fixed_size_split(text: str, chunk_size: int = 800, overlap: int = 120) -> list[dict]:
    """Baseline đối chiếu: Cắt văn bản theo độ dài ký tự cố định kèm vị trí start/end."""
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
    """Chiến lược chính được chọn: Cắt đệ quy giữ ranh giới đoạn/câu và gắn overlap một lần theo ranh giới từ."""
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


def chunk_statistics(chunks: list[dict], strategy_name: str | None = None) -> dict:
    """Thống kê số lượng và phân bố độ dài ký tự của tập chunk."""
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


def _build_chunk_record(chunk_id: int, text: str, page_item: dict, strategy: str, extra: dict | None = None) -> dict:
    """Chuẩn hóa schema metadata cho mỗi chunk theo đúng yêu cầu truy vết nguồn (mục 3.2 & 6.1)."""
    record = {
        "chunk_id": chunk_id,
        "text": text,
        "source": page_item["source"],
        "page": page_item["page"],
        "section": page_item["section"],
        "strategy": strategy,
        "document_id": page_item.get("document_id", page_item["source"]),
        "source_url": page_item.get("source_url", page_item.get("doi_url", "N/A")),
        "title": page_item["title"],
        "authors": page_item["authors"],
        "year": page_item["year"],
        "venue": page_item["venue"],
        "document_type": page_item["document_type"],
        "doi_url": page_item["doi_url"],
    }
    if extra:
        record.update(extra)
    return record


def build_chunks(
    pages_data: list[dict],
    strategy: str = "recursive",
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict]:
    """Tạo danh sách chunk chuẩn hóa metadata và đánh số chunk_id thống nhất ('recursive' chính hoặc 'fixed' baseline)."""
    if strategy not in ("recursive", "fixed"):
        raise ValueError("Strategy phải là 'recursive' hoặc 'fixed'")

    all_chunks = []
    chunk_id = 0

    for page_item in pages_data:
        text = page_item["text"]
        if strategy == "recursive":
            for piece in recursive_split(text, chunk_size, overlap):
                all_chunks.append(_build_chunk_record(chunk_id, piece, page_item, "recursive"))
                chunk_id += 1
        else:
            for item in fixed_size_split(text, chunk_size, overlap):
                all_chunks.append(
                    _build_chunk_record(
                        chunk_id,
                        item["text"],
                        page_item,
                        "fixed",
                        {"start_char": item["start_char"], "end_char": item["end_char"]},
                    )
                )
                chunk_id += 1

    return all_chunks
