import json
import re
from pathlib import Path
import pymupdf


_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
}

_KNOWN_SECTIONS = (
    "abstract",
    "introduction",
    "related work",
    "background",
    "methodology",
    "method",
    "our method",
    "methods",
    "approach",
    "experiments",
    "experimental setup",
    "experimental settings",
    "results",
    "evaluation",
    "analysis",
    "discussion",
    "limitations",
    "broader impact",
    "conclusion",
    "conclusions",
    "acknowledgement",
    "acknowledgements",
    "acknowledgments",
    "references",
    "appendix",
)

_SECTION_NUM_PATTERN = re.compile(
    r"^(?:(?:[1-9]|1[0-5])(?:\.(?:[1-9]|1[0-5]))*\.?|[A-Z]\.(?:[1-9]|1[0-5]))\s+[A-ZÀ-Ỹ][^\n]{2,70}$"
)


def clean_pdf_text(text: str) -> str:
    """Làm sạch các lỗi cơ bản khi trích xuất PDF."""
    for lig, replacement in _LIGATURES.items():
        text = text.replace(lig, replacement)
    # Nối từ bị ngắt dòng bằng dấu gạch nối (vd: "trans-\nformer" -> "transformer")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    # Chuẩn hóa nhiều dòng trống liên tiếp thành 1 dòng trống
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Loại bỏ khoảng trắng dư thừa trên cùng một dòng
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _is_section_heading(line: str) -> bool:
    """Kiểm tra một dòng có phải là tiêu đề mục học thuật hay không."""
    if not line or len(line) > 80:
        return False
    if line.lower().startswith("published as a conference paper"):
        return False
    if line.endswith((".", ",", ";")):
        return False

    # Loại trừ các dòng bảng số liệu chứa ký hiệu % hoặc nhiều cụm số
    if "%" in line or len(re.findall(r"\b\d+(?:\.\d+)?\b", line)) >= 3:
        return False

    # Dạng đánh số hợp lệ: "1 Introduction", "3.2 INSTRUCTION TUNING", "A.1 CASE STUDY"
    if _SECTION_NUM_PATTERN.match(line):
        return True

    # Dạng tên section chuẩn đứng riêng trên một dòng
    normalized = re.sub(r"^(?:[1-9]|1[0-5])(?:\.(?:[1-9]|1[0-5]))*\.?\s*", "", line).strip().lower()
    if normalized in _KNOWN_SECTIONS:
        return True

    return False


def detect_section(page_text: str, current_section: str) -> str:
    """Nhận diện tiêu đề mục (Section) phổ biến trong bài báo khoa học."""
    lines = [line.strip() for line in page_text.split("\n") if line.strip()]
    for idx, line_clean in enumerate(lines):
        # Xử lý trường hợp PyMuPDF tách số mục và tên mục thành 2 dòng liên tiếp (vd: "3\nOUR METHOD")
        if re.match(r"^(?:[1-9]|1[0-5](?:\.(?:[1-9]|1[0-5]))*|[A-Z]\.(?:[1-9]|1[0-5]))$", line_clean) and idx + 1 < len(lines):
            next_line = lines[idx + 1]
            if next_line.isupper() or next_line.lower() in _KNOWN_SECTIONS:
                combined = f"{line_clean} {next_line}"
                if _is_section_heading(combined):
                    return combined
        if _is_section_heading(line_clean):
            return line_clean
    return current_section


def load_pdfs_with_metadata(pdf_dir: str, metadata_path: str) -> list[dict]:
    """Đọc toàn bộ PDF theo từng trang kèm metadata học thuật."""
    meta_path = Path(metadata_path)
    meta_map = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    pages_data = []
    for pdf_file in sorted(Path(pdf_dir).glob("*.pdf")):
        filename = pdf_file.name
        doc_meta = dict(
            meta_map.get(
                filename,
                {
                    "title": pdf_file.stem,
                    "authors": "Unknown",
                    "year": "N/A",
                    "venue": "N/A",
                    "document_type": "Paper",
                    "doi_url": "N/A",
                },
            )
        )
        doc_meta.setdefault("document_id", re.sub(r"[^a-zA-Z0-9_-]+", "_", pdf_file.stem).lower())
        doc_meta.setdefault("source_url", doc_meta.get("doi_url", "N/A"))

        doc = pymupdf.open(pdf_file)
        current_section = "Title / Abstract"

        for page_idx in range(len(doc)):
            raw_text = doc[page_idx].get_text("text")
            cleaned = clean_pdf_text(raw_text)
            if not cleaned:
                continue

            current_section = detect_section(cleaned, current_section)
            pages_data.append(
                {
                    "text": cleaned,
                    "source": filename,
                    "page": page_idx + 1,
                    "section": current_section,
                    **doc_meta,
                }
            )
        doc.close()

    return pages_data
