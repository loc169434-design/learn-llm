from __future__ import annotations

import os
from functools import lru_cache
from pickle import EMPTY_LIST
from typing import Literal, Protocol

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from lesson20 import cosine_similarity, embed_texts
from lesson21 import CHAT_MODEL, RAW_MANUAL_TEXT
from lesson22 import EVAL_CASES, load_or_build_vector_index

load_dotenv()

DEFAULT_MIN_SCORE = 0.65

MANUAL_GUARDRAIL_SYSTEM_PROMPT = """
Bạn là trợ lý sổ tay ô tô rảnh tay trên xe hơi tại Việt Nam.
Quy tắc BẮT BUỘC (Tầng 2 - LLM Guardrail):
1. CHỈ trả lời nếu thông tin thực sự có trong các [Đoạn #...] được cung cấp.
2. Nếu câu hỏi KHÔNG liên quan hoặc tài liệu KHÔNG chứa câu trả lời (kể cả câu hỏi bẫy có chứa từ "xe", "ô tô", "giá cổ phiếu"...):
   - Đặt `answered = false`
   - Đặt `citations = []`
   - Đặt `answer_tts = "Xin lỗi, sổ tay xe hiện không có thông tin về vấn đề này."`
3. Nếu tài liệu CÓ câu trả lời:
   - Đặt `answered = true`
   - Viết `answer_tts` thật ngắn gọn, tự nhiên bằng tiếng Việt (dưới 35 từ) để đọc qua loa xe.
   - Ghi đúng danh sách số thứ tự đoạn đã dùng vào `citations` (ví dụ: [2] hoặc [2, 3]).
""".strip()


# ==============================================================================
# 1. HỢP ĐỒNG DỮ LIỆU (Pydantic Schemas — tương đương @Serializable DTO bên Android)
# ==============================================================================


class ManualAskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=300, description="Câu hỏi của tài xế")
    min_score: float = Field(default=DEFAULT_MIN_SCORE, ge=0.0, le=1.0)


class LlmRagDraft(BaseModel):
    """Schema nội bộ ép Gemini trả về đúng cấu trúc ở Tầng 2 (LLM Guardrail)."""

    answered: bool
    answer_tts: str
    citations: list[int] = Field(default_factory=list)


class ManualRagResponse(BaseModel):
    """Hợp đồng JSON trả về cho App Android Retrofit."""

    answered: bool
    answer_tts: str
    citations: list[int] = Field(default_factory=list)
    blocked_at: Literal["NONE", "RETRIEVAL_GATE", "LLM_GUARDRAIL"]
    top_score: float = Field(..., ge=-1.0, le=1.0)


# ==============================================================================
# 2. HIỆU CHUẨN NGƯỠNG MIN_SCORE BẰNG KHOA HỌC (Threshold Calibration)
# ==============================================================================


def calibrate_min_score(scored_cases: list[dict]) -> dict:
    """
    TODO 1: Tự động tìm "Vùng Vàng" ngưỡng `min_score*` từ danh sách điểm thực nghiệm.

    Input `scored_cases`: danh sách các dict có dạng:
      {"question": str, "should_answer": bool, "max_score": float}

    Yêu cầu logic:
    1. Tách riêng 2 danh sách điểm:
       - `in_scores`: các `max_score` có `should_answer` là True (nhóm sổ tay xe)
       - `out_scores`: các `max_score` có `should_answer` là False (nhóm ngoài lề)
    2. Nếu 1 trong 2 danh sách rỗng -> `raise ValueError(...)`.
    3. Tính:
       - `min_in`: điểm THẤP NHẤT của nhóm trong sổ tay
       - `max_out`: điểm CAO NHẤT của nhóm ngoài lề
       - `optimal_threshold`: trung bình cộng của `max_out` và `min_in` (làm tròn 4 chữ số thập phân)
       - `safety_margin`: một nửa khoảng cách `(min_in - max_out) / 2` (làm tròn 4 chữ số thập phân)
       - `is_separable`: `True` nếu `min_in > max_out`, ngược lại `False`
    4. Trả về dict gồm đúng 5 key:
       `{"min_in": ..., "max_out": ..., "optimal_threshold": ..., "safety_margin": ..., "is_separable": ...}`
    """
    in_scores = [c["max_score"] for c in scored_cases if c["should_answer"]]
    out_scores = [c["max_score"] for c in scored_cases if c["should_answer"] == False]
    if in_scores is [] or out_scores is []:
        raise ValueError("Danh sách rỗng")
    min_in = min(in_scores)
    max_out = max(out_scores)
    optimal_threshold = round((max_out + min_in) / 2, 4)
    safety_margin = round((min_in - max_out) / 2, 4)
    is_separable = True if min_in > max_out else False
    print("dataa tesst", {"min_in": min_in, "max_out": max_out, "optimal_threshold": optimal_threshold,
                          "safety_margin": safety_margin, "is_separable": is_separable})
    return {"min_in": min_in, "max_out": max_out, "optimal_threshold": optimal_threshold,
            "safety_margin": safety_margin, "is_separable": is_separable}


# ==============================================================================
# 3. SINGLETON VECTOR INDEX TRONG RAM & HELPER RETRIEVAL
# ==============================================================================


@lru_cache(maxsize=1)
def get_cached_vector_index() -> tuple[list[str], list[np.ndarray]]:
    """Nạp Vector Index ĐÚNG 1 LẦN vào RAM (tương đương @Singleton Repository trong Hilt)."""
    chunks, vectors = load_or_build_vector_index(RAW_MANUAL_TEXT)
    return chunks, [np.asarray(vec) for vec in vectors]


def retrieve_with_top_score(
        query: str,
        chunks: list[str],
        chunk_vectors: list[np.ndarray],
        top_k: int = 2,
        min_score: float = DEFAULT_MIN_SCORE,
) -> tuple[list[dict], float]:
    """
    Tìm top_k đoạn đạt ngưỡng `min_score` VÀ luôn trả về `top_score` cao nhất
    (kể cả khi bị chặn ở Tầng 1) để log giám sát Observability.
    """
    query_vec = embed_texts([query])[0]
    scored: list[dict] = []
    for idx, (chunk, vec) in enumerate(zip(chunks, chunk_vectors)):
        score = float(cosine_similarity(query_vec, vec))
        scored.append({"chunk_id": idx + 1, "score": round(score, 4), "text": chunk})

    scored.sort(key=lambda item: item["score"], reverse=True)
    top_score = scored[0]["score"] if scored else 0.0
    matched = [item for item in scored if item["score"] >= min_score][:top_k]
    return matched, top_score


# ==============================================================================
# 4. INTERFACE PROTOCOL & SERVICE KHIÊN 2 TẦNG (DI chuẩn Production)
# ==============================================================================


class ManualRagService(Protocol):
    def ask(self, question: str, min_score: float = DEFAULT_MIN_SCORE) -> ManualRagResponse: ...


class GeminiManualRagService:
    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("Chưa cấu hình GEMINI_API_KEY trong file .env")
        self._client = genai.Client(api_key=api_key)

    def ask(self, question: str, min_score: float = DEFAULT_MIN_SCORE) -> ManualRagResponse:
        """
        TODO 2: Cài đặt Kiến trúc Khiên 2 Tầng (RETRIEVAL_GATE -> LLM_GUARDRAIL).

        Hướng dẫn từng bước:
        1. Lấy `(chunks, vectors)` từ Singleton trong RAM `get_cached_vector_index()`.
        2. Gọi `retrieve_with_top_score(question, chunks, vectors, top_k=2, min_score=min_score)`
           để nhận về `(matches, top_score)`.
        3. [TẦNG 1 - RETRIEVAL_GATE]: Nếu `matches` rỗng -> CHẶN NGAY (không gọi Gemini!),
           trả về `ManualRagResponse` với:
           - `answered=False`
           - `answer_tts="Xin lỗi, sổ tay xe hiện không có thông tin về vấn đề này."`
           - `citations=[]`
           - `blocked_at="RETRIEVAL_GATE"`
           - `top_score=top_score`
        4. [TẦNG 2 - LLM_GUARDRAIL]: Nếu có `matches`:
           - Ghép `context` gồm các dòng `"[Đoạn #<chunk_id>] <text>"` cách nhau bởi `"\\n\\n"`.
           - Gọi `self._client.models.generate_content(...)` với:
             * `model=CHAT_MODEL`
             * `system_instruction=MANUAL_GUARDRAIL_SYSTEM_PROMPT`
             * `response_mime_type="application/json"`
             * `response_schema=LlmRagDraft`
             * `temperature=0.0`
           - Lấy kết quả `draft: LlmRagDraft` từ `response.parsed` (fallback `LlmRagDraft.model_validate_json(response.text or "{}")`).
           - Nếu `draft.answered` là `False` -> trả về `ManualRagResponse` với `answered=False`,
             `citations=[]`, `blocked_at="LLM_GUARDRAIL"`, `top_score=top_score`.
           - Nếu `draft.answered` là `True` -> trả về `ManualRagResponse` với `answered=True`,
             `answer_tts=draft.answer_tts`, `citations=draft.citations`,
             `blocked_at="NONE"`, `top_score=top_score`.
        """
        chunks, vectors = get_cached_vector_index()
        matches, top_score = retrieve_with_top_score(question, chunks, vectors, top_k=2, min_score=min_score)
        # [TẦNG 1 - RETRIEVAL_GATE]
        if not matches:
            return ManualRagResponse(
                answered=False,
                answer_tts="Xin lỗi, sổ tay xe hiện không có thông tin về vấn đề này.",
                citations=[],
                blocked_at="RETRIEVAL_GATE",
                top_score=top_score,

            )
        else:
            context = "\n\n".join(f"[Đoạn #{m['chunk_id']}] {m['text']}" for m in matches)
            user_prompt = f"Tài liệu sổ tay xe:\n{context}\n\nCâu hỏi của tài xế: {question}"
            response = self._client.models.generate_content(
                model=CHAT_MODEL,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=MANUAL_GUARDRAIL_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=LlmRagDraft,
                    temperature=0.0,
                ),
            )
            if isinstance(response.parsed, LlmRagDraft):
                draft = response.parsed
            else:
                draft = LlmRagDraft.model_validate_json(response.text or "{}")
        if not draft.answered:
            return ManualRagResponse(
                answered=False,
                answer_tts=draft.answer_tts,
                citations=[],
                blocked_at="LLM_GUARDRAIL",
                top_score=top_score,
            )

        return ManualRagResponse(
            answered=True,
            answer_tts=draft.answer_tts,
            citations=draft.citations,
            blocked_at="NONE",
            top_score=top_score,
        )


def get_manual_rag_service() -> ManualRagService:
    return GeminiManualRagService()


# ==============================================================================
# 5. PRODUCTION FASTAPI ENDPOINT (Cho Android Retrofit gọi)
# ==============================================================================

app = FastAPI(title="DriveSafeAI — Car Manual RAG API (Lesson 23)")


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/manual/ask", response_model=ManualRagResponse)
def ask_car_manual(
        req: ManualAskRequest,
        service: ManualRagService = Depends(get_manual_rag_service),
) -> ManualRagResponse:
    """
    TODO 3: Nối request vào `service` đã được tiêm qua Dependency Injection (`Depends`).

    Yêu cầu:
    1. Gọi `service.ask(question=req.question, min_score=req.min_score)` và trả về kết quả.
    2. Bắt lỗi `ValueError` (VD thiếu API key) và `raise HTTPException(status_code=500, detail=str(exc))`
       — lưu ý: KHÔNG trả thẳng exception object (sẽ gây lỗi ResponseValidationError!).
    """
    try:
        answer = service.ask(question=req.question, min_score=req.min_score)
        return answer
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Lỗi gọi Gemini: {e}")

# ==============================================================================
# 6. CHẠY THỰC NGHIỆM THẬT: ĐO ĐIỂM COSINE & HIỆU CHUẨN NGƯỠNG TRÊN EVAL_CASES
# ==============================================================================

if __name__ == "__main__":
    chunks, vectors = get_cached_vector_index()
    print(f"Đã nạp sẵn {len(chunks)} chunks trong RAM.")

    scored_cases: list[dict] = []
    for case in EVAL_CASES:
        _, top_score = retrieve_with_top_score(case["question"], chunks, vectors, min_score=0.0)
        scored_cases.append(
            {
                "question": case["question"],
                "should_answer": case["should_answer"],
                "max_score": top_score,
            }
        )
        tag = "IN-DOMAIN " if case["should_answer"] else "OUT-DOMAIN"
        print(f"  [{tag}] top_score = {top_score:.4f} | {case['question']}")

    calibration = calibrate_min_score(scored_cases)
    print("\n✓ Kết quả Hiệu chuẩn ngưỡng (Threshold Calibration):")
    print(f"  max_out           = {calibration['max_out']}")
    print(f"  min_in            = {calibration['min_in']}")
    print(f"  optimal_threshold = {calibration['optimal_threshold']} (safety_margin = ±{calibration['safety_margin']})")

    # Chạy thử Khiên 2 Tầng với câu hỏi bẫy dính từ khóa xe!
    service = GeminiManualRagService()
    demo_questions = [
        "Lốp dự phòng nhỏ chạy tối đa bao nhiêu km/h?",
        "Giá Bitcoin hôm nay tăng hay giảm?",
        "Giá cổ phiếu hãng xe VinFast hôm nay bao nhiêu?",
    ]
    print("\n✓ Thử nghiệm Khiên 2 Tầng trực tiếp với Gemini:")
    for q in demo_questions:
        res = service.ask(q, min_score=calibration["optimal_threshold"])
        print(
            f"  Q: {q}\n"
            f"     -> answered={res.answered} | blocked_at={res.blocked_at} "
            f"| top_score={res.top_score} | citations={res.citations}\n"
            f"     -> TTS: {res.answer_tts}"
        )
