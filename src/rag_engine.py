import json
import os
import re
import tomllib
from pathlib import Path
from google import genai
from google.genai import errors as genai_errors


# Nếu muốn dán trực tiếp trong file code để test nhanh (không khuyến khích khi đẩy lên Git):
GEMINI_API_KEY = ""

DEFAULT_MODEL = "gemini-4-hydrogen"

DEFAULT_GEMINI_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite"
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


_EXHAUSTED_MODELS: set[str] = set()

FALLBACK_MODEL_POOL = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-4-argon",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
]


def normalize_model_name(model_name: str) -> str:
    """Chuẩn hóa tên model (vd: models/gemini-4.0-hydrogen -> gemini-4-hydrogen)."""
    cleaned = (model_name or DEFAULT_MODEL).strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    cleaned = re.sub(r"^gemini-4\.0-", "gemini-4-", cleaned)
    return cleaned


def _generate_with_fallback(client: genai.Client, model_name: str, contents: str) -> tuple[str, str]:
    """Gọi generate_content kèm xoay vòng các model khả dụng khi gặp 404/429/503."""
    primary = normalize_model_name(model_name)
    candidates = []
    for m in [primary, *FALLBACK_MODEL_POOL]:
        if m not in candidates and m not in _EXHAUSTED_MODELS:
            candidates.append(m)

    if not candidates:
        candidates = [primary, DEFAULT_MODEL]

    last_exc: genai_errors.APIError | None = None
    for idx, candidate in enumerate(candidates):
        try:
            response = client.models.generate_content(model=candidate, contents=contents)
            return response.text or "", candidate
        except genai_errors.APIError as exc:
            last_exc = exc
            code = getattr(exc, "code", None)
            if code in (404, 429):
                _EXHAUSTED_MODELS.add(candidate)
            if code in (404, 429, 503) and idx < len(candidates) - 1:
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Không tìm thấy model Gemini khả dụng.")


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
    try:
        answer_text, used_model = _generate_with_fallback(client, model_name, prompt)
    except genai_errors.APIError as exc:
        return {
            "answer": (
                f"⚠️ Không gọi được Gemini API (mã lỗi {getattr(exc, 'code', 'API')}: hết quota Free Tier hoặc quá tải). "
                "Vui lòng thử lại sau hoặc đổi API key khác.\n\n"
                "Ngữ cảnh đã truy xuất:\n\n" + context[:1200]
            ),
            "context_tokens_est": tokens_est,
            "context_words": len(context.split()),
            "sources_used": retrieved_chunks,
            "llm_called": False,
            "model_name": normalize_model_name(model_name),
            "agent_profile": agent_profile,
            "error": str(exc),
        }

    return {
        "answer": answer_text,
        "context_tokens_est": tokens_est,
        "context_words": len(context.split()),
        "sources_used": retrieved_chunks,
        "llm_called": True,
        "model_name": used_model,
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
    try:
        answer_text, used_model = _generate_with_fallback(client, model_name, prompt)
        return {"answer": answer_text, "llm_called": True, "model_name": used_model}
    except genai_errors.APIError as exc:
        return {
            "answer": f"⚠️ Không gọi được chế độ No-RAG (mã lỗi {getattr(exc, 'code', 'API')}).",
            "llm_called": False,
            "error": str(exc),
        }


def evaluate_chunking_comparison(
    query: str,
    strategy_bundles: dict[str, dict],
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> str:
    """Dùng LLM đánh giá định tính chiến lược chính (Recursive) và baseline (Fixed-size) theo mục 3.4 & 6.3."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return "⚠️ Chưa có `GEMINI_API_KEY` để AI phân tích so sánh 2 chiến lược."

    fixed_b = strategy_bundles["fixed"]
    rec_b = strategy_bundles["recursive"]

    prompt = f"""Bạn đang đánh giá chiến lược Chunking chính (Recursive) so với baseline (Fixed-size) cho hệ thống Hybrid RAG.

CÂU HỎI GỐC:
{query}

================ RECURSIVE (CHÍNH) RETRIEVED CONTEXT ================
{rec_b['context']}

================ FIXED-SIZE (BASELINE) RETRIEVED CONTEXT ================
{fixed_b['context']}

================ RECURSIVE (CHÍNH) RAG ANSWER ================
{rec_b['answer']}

================ FIXED-SIZE (BASELINE) RAG ANSWER ================
{fixed_b['answer']}

Hãy đánh giá 2 chiến lược CHỈ dựa trên thông tin ở trên, trả lời bằng tiếng Việt theo đúng cấu trúc:
1. SO SÁNH RETRIEVED CONTEXT (độ đầy đủ thông tin, tính liền mạch, có bị cắt giữa câu/ý không, khả năng truy vết source/page).
2. SO SÁNH CÂU TRẢ LỜI RAG & CITATION (câu nào đầy đủ, đúng ngữ cảnh hơn; trích dẫn nguồn/trang có chính xác không).
3. KẾT LUẬN (so sánh Recursive vs Fixed-size cho câu hỏi này và giải thích lý do)."""

    client = genai.Client(api_key=resolved_key)
    eval_text, _ = _generate_with_fallback(client, model_name, prompt)
    return eval_text


def judge_rag_answer(
    query: str,
    retrieved_chunks: list[dict],
    answer: str,
    model_name: str = DEFAULT_MODEL,
    api_key: str | None = None,
) -> dict | None:
    """Chấm điểm chất lượng câu trả lời RAG và Citation Correctness (mục 3.4 & 6.3)."""
    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        return None

    context = build_context(retrieved_chunks)
    judge_prompt = f"""Bạn là giám khảo đánh giá hệ thống RAG học thuật. Hãy chấm điểm CÂU TRẢ LỜI dựa CHỈ trên NGỮ CẢNH và CÂU HỎI bên dưới.

CÂU HỎI:
{query}

NGỮ CẢNH:
{context}

CÂU TRẢ LỜI CẦN CHẤM:
{answer}

Trả về DUY NHẤT một JSON hợp lệ (không thêm markdown) với các trường:
{{
  "correctness": <số nguyên 1-5: tính đúng về mặt nội dung so với ngữ cảnh>,
  "completeness": <số nguyên 1-5: mức độ trả lời đầy đủ câu hỏi dựa trên ngữ cảnh>,
  "faithfulness": <số nguyên 1-5: mức độ bám nguồn, không bịa đặt ngoài ngữ cảnh>,
  "citation_correctness": <số nguyên 1-5: các nguồn [Authors, Year, ..., trang X] được gắn có thực sự chứa thông tin được trích dẫn hay không>,
  "all_citations_supported": <true hoặc false>,
  "comment": "<nhận xét ngắn gọn 1 câu bằng tiếng Việt>"
}}"""

    try:
        client = genai.Client(api_key=resolved_key)
        raw_text, _ = _generate_with_fallback(client, model_name, judge_prompt)
        raw = (raw_text or "").strip()
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        return json.loads(match.group(0))
    except Exception:
        return None
