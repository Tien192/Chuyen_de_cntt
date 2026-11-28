import os
import tomllib
from pathlib import Path
from google import genai


# Nếu muốn dán trực tiếp trong file code để test nhanh (không khuyến khích khi đẩy lên Git):
GEMINI_API_KEY = ""

DEFAULT_MODEL = "gemini-3.8-flash"

DEFAULT_GEMINI_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
]

AGENT_PROFILES = {
    "Trợ lý Nghiên cứu Chuẩn": (
        "Vai trò: Trợ lý nghiên cứu tổng hợp thông tin đầy đủ, giải thích rõ khái niệm, phương pháp, "
        "dữ liệu và kết quả thực nghiệm từ các nguồn được cung cấp."
    ),
    "Chuyên gia So sánh & Phản biện": (
        "Vai trò: Chuyên gia phân tích và đối chiếu nhiều công trình. Khi trả lời, ưu tiên lập luận so sánh "
        "điểm giống/khác, ưu điểm, hạn chế, giả định và kết quả giữa từng tài liệu/phương pháp (có thể trình bày "
        "bảng hoặc gạch đầu dòng đối chiếu rõ ràng theo từng nguồn)."
    ),
    "Tóm tắt Học thuật Súc tích": (
        "Vai trò: Trợ lý tóm tắt nhanh theo cấu trúc cô đọng (Mục tiêu -> Phương pháp -> Kết quả chính -> Hạn chế), "
        "giữ câu ngắn gọn nhưng vẫn gắn đầy đủ citation sau mỗi ý."
    ),
}

SYSTEM_PROMPT = """Bạn là Trợ lý Nghiên cứu Đa Tài Liệu chính xác và trung thực.
QUY TẮC BẮT BUỘC:
1. CHỈ sử dụng thông tin có trong phần NGỮ CẢNH (CONTEXT) được cung cấp. Không dùng kiến thức bên ngoài.
2. Nếu NGỮ CẢNH không đủ thông tin để trả lời, hãy nói rõ: "Tài liệu hiện tại không cung cấp đủ thông tin để trả lời câu hỏi này."
3. Mọi ý hoặc nhóm ý đều PHẢI gắn trích dẫn ngay sau câu theo định dạng: [Authors, Year, Section, trang X].
4. Khi tổng hợp hoặc so sánh từ nhiều tài liệu, phải tách bạch rõ nguồn nào nói gì; TUYỆT ĐỐI không gộp các kết luận khác nhau thành một khẳng định chung không có căn cứ.
5. Trả lời bằng tiếng Việt rõ ràng, học thuật (giữ nguyên thuật ngữ chuyên ngành tiếng Anh nếu cần)."""


def resolve_gemini_api_key(explicit_key: str | None = None) -> str:
    """Tìm GEMINI_API_KEY theo thứ tự: tham số truyền vào -> biến trong code -> .streamlit/secrets.toml -> .env -> env máy."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()

    if GEMINI_API_KEY and GEMINI_API_KEY.strip():
        return GEMINI_API_KEY.strip()

    secrets_file = Path(".streamlit/secrets.toml")
    if secrets_file.exists():
        try:
            data = tomllib.loads(secrets_file.read_text(encoding="utf-8"))
            secret_key = str(data.get("GEMINI_API_KEY", "")).strip()
            if secret_key:
                return secret_key
        except Exception:
            pass

    dotenv_file = Path(".env")
    if dotenv_file.exists():
        for line in dotenv_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "GEMINI_API_KEY":
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    return os.getenv("GEMINI_API_KEY", "").strip()


def _is_supported_text_model(model_id: str) -> bool:
    lowered = model_id.lower()
    if not (lowered.startswith("gemini-") or lowered.startswith("gemma-")):
        return False
    excluded_tokens = ("image", "nano-banana", "deep-research", "omni", "gemini-2.5-")
    return not any(tok in lowered for tok in excluded_tokens)


def list_available_models(api_key: str | None = None) -> list[str]:
    """Lấy danh sách model Gemini văn bản khả dụng; fallback về danh sách mặc định nếu lỗi hoặc chưa có key."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return list(DEFAULT_GEMINI_MODELS)

    try:
        client = genai.Client(api_key=resolved_key)
        fetched = []
        for m in client.models.list():
            actions = getattr(m, "supported_actions", []) or []
            if "generateContent" not in actions:
                continue
            model_id = m.name.replace("models/", "")
            if _is_supported_text_model(model_id):
                fetched.append(model_id)

        if not fetched:
            return list(DEFAULT_GEMINI_MODELS)

        ordered = [m for m in DEFAULT_GEMINI_MODELS if m in fetched]
        extras = [m for m in fetched if m not in ordered]
        return ordered + extras
    except Exception:
        return list(DEFAULT_GEMINI_MODELS)


def build_context(retrieved_chunks: list[dict]) -> str:
    blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        header = (
            f"[Nguồn {i} | File: {c['source']} | Strategy: {c.get('strategy', 'unknown')} | "
            f"Chunk ID: {c['chunk_id']} | Authors: {c['authors']} | Year: {c['year']} | "
            f"Title: {c['title']} | Section: {c['section']} | Trang: {c['page']}]"
        )
        blocks.append(f"{header}\n{c['text']}")
    return "\n\n---\n\n".join(blocks)


def estimate_token_count(text: str) -> int:
    """Ước lượng số token (~1.33 token/từ cho văn bản học thuật Anh-Việt)."""
    words = len(text.split())
    return max(1, round(words * 1.33)) if words > 0 else 0


def generate_answer(
    query: str,
    retrieved_chunks: list[dict],
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
    agent_profile: str = "Trợ lý Nghiên cứu Chuẩn",
) -> dict:
    context = build_context(retrieved_chunks)
    tokens_est = estimate_token_count(context)
    role_instruction = AGENT_PROFILES.get(agent_profile, AGENT_PROFILES["Trợ lý Nghiên cứu Chuẩn"])
    prompt = (
        f"{SYSTEM_PROMPT}\n\n{role_instruction}\n\n"
        f"NGỮ CẢNH:\n{context}\n\nCÂU HỎI:\n{query}\n\nTRẢ LỜI:"
    )

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return {
            "answer": (
                "⚠️ Chưa có `GEMINI_API_KEY`. Bạn có thể điền trực tiếp vào `.streamlit/secrets.toml`, "
                "`GEMINI_API_KEY` trong `src/rag_engine.py`, hoặc nhập tạm ở thanh bên trái.\n\n"
                "Dưới đây là ngữ cảnh đã truy xuất để kiểm tra:\n\n" + context[:1200]
            ),
            "context_tokens_est": tokens_est,
            "context_words": len(context.split()),
            "sources_used": retrieved_chunks,
            "llm_called": False,
            "model_name": model_name,
            "agent_profile": agent_profile,
        }

    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(model=model_name, contents=prompt)

    return {
        "answer": response.text,
        "context_tokens_est": tokens_est,
        "context_words": len(context.split()),
        "sources_used": retrieved_chunks,
        "llm_called": True,
        "model_name": model_name,
        "agent_profile": agent_profile,
    }


def generate_no_rag_answer(
    query: str,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> dict:
    """Sinh câu trả lời trực tiếp từ LLM không kèm Context để đối chiếu RAG vs No-RAG (Buổi 2)."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return {"answer": "⚠️ Chưa có `GEMINI_API_KEY` để gọi chế độ No-RAG.", "llm_called": False}

    prompt = (
        "Hãy trả lời câu hỏi nghiên cứu sau bằng tiếng Việt dựa trên kiến thức sẵn có của bạn "
        "(không có ngữ cảnh tài liệu được cung cấp):\n\n"
        f"CÂU HỎI: {query}"
    )
    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return {"answer": response.text, "llm_called": True}


def evaluate_chunking_comparison(
    query: str,
    strategy_bundles: dict[str, dict],
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> str:
    """Dùng LLM đánh giá định tính 3 chiến lược Chunking (Fixed-size, Recursive, Semantic) theo cấu trúc Buổi 4."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return "⚠️ Chưa có `GEMINI_API_KEY` để AI phân tích so sánh 3 chiến lược."

    fixed_b = strategy_bundles["fixed"]
    rec_b = strategy_bundles["recursive"]
    sem_b = strategy_bundles["semantic"]

    prompt = f"""Bạn đang đánh giá 3 chiến lược Chunking cho một hệ thống Hybrid RAG.

CÂU HỎI GỐC:
{query}

================ FIXED-SIZE RETRIEVED CONTEXT ================
{fixed_b['context']}

================ RECURSIVE RETRIEVED CONTEXT ================
{rec_b['context']}

================ SEMANTIC RETRIEVED CONTEXT ================
{sem_b['context']}

================ FIXED-SIZE RAG ANSWER ================
{fixed_b['answer']}

================ RECURSIVE RAG ANSWER ================
{rec_b['answer']}

================ SEMANTIC RAG ANSWER ================
{sem_b['answer']}

Hãy đánh giá 3 chiến lược CHỈ dựa trên thông tin ở trên, trả lời bằng tiếng Việt theo đúng cấu trúc:
1. SO SÁNH RETRIEVED CONTEXT (độ đầy đủ thông tin, tính liền mạch, có bị cắt giữa câu/ý không, mức độ trùng lặp, khả năng truy vết source/page).
2. SO SÁNH CÂU TRẢ LỜI RAG (câu nào đầy đủ & đúng ngữ cảnh nhất, có nguy cơ suy diễn ngoài context không, trích dẫn nguồn/trang có chính xác không).
3. KẾT LUẬN (xếp hạng 3 chiến lược cho câu hỏi này và giải thích lý do; nếu chưa đủ dữ liệu để kết luận tổng quát thì nêu rõ)."""

    client = genai.Client(api_key=resolved_key)
    response = client.models.generate_content(model=model_name, contents=prompt)
    return response.text
