from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from lesson23 import (
    DEFAULT_MIN_SCORE,
    ManualRagResponse,
    app,
    calibrate_min_score,
    get_manual_rag_service,
)


class MockManualRagService:
    """Fake Service cho Unit Test (chạy 0.05s, tốn $0 quota — giống Fake Repo bên Android)."""

    def ask(self, question: str, min_score: float = DEFAULT_MIN_SCORE) -> ManualRagResponse:
        q_lower = question.lower()
        if "bitcoin" in q_lower or "bún bò" in q_lower:
            return ManualRagResponse(
                answered=False,
                answer_tts="Xin lỗi, sổ tay xe hiện không có thông tin về vấn đề này.",
                citations=[],
                blocked_at="RETRIEVAL_GATE",
                top_score=0.57,
            )
        if "cổ phiếu" in q_lower:
            return ManualRagResponse(
                answered=False,
                answer_tts="Xin lỗi, sổ tay xe hiện không có thông tin về vấn đề này.",
                citations=[],
                blocked_at="LLM_GUARDRAIL",
                top_score=0.66,
            )
        return ManualRagResponse(
            answered=True,
            answer_tts="Lốp dự phòng nhỏ chỉ chạy tối đa 80 km/h và không quá 100 km.",
            citations=[2],
            blocked_at="NONE",
            top_score=0.78,
        )


def setup_function() -> None:
    app.dependency_overrides[get_manual_rag_service] = lambda: MockManualRagService()


def teardown_function() -> None:
    app.dependency_overrides.clear()


client = TestClient(app)


def test_calibrate_min_score_finds_golden_zone() -> None:
    scored_cases = [
        {"question": "Lốp dự phòng?", "should_answer": True, "max_score": 0.78},
        {"question": "Rửa xe Auto Hold?", "should_answer": True, "max_score": 0.73},
        {"question": "Bún bò Huế?", "should_answer": False, "max_score": 0.50},
        {"question": "Giá Bitcoin?", "should_answer": False, "max_score": 0.57},
    ]
    result = calibrate_min_score(scored_cases)
    assert result["min_in"] == 0.73
    assert result["max_out"] == 0.57
    assert result["optimal_threshold"] == 0.65
    assert result["safety_margin"] == 0.08
    assert result["is_separable"] is True


def test_calibrate_min_score_raises_when_missing_group() -> None:
    only_in_domain = [{"question": "Lốp dự phòng?", "should_answer": True, "max_score": 0.78}]
    with pytest.raises(ValueError):
        calibrate_min_score(only_in_domain)


def test_manual_ask_in_domain_returns_tts_and_citations() -> None:
    response = client.post(
        "/api/v1/manual/ask",
        json={"question": "Lốp dự phòng nhỏ chạy tối đa bao nhiêu km/h?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answered"] is True
    assert data["blocked_at"] == "NONE"
    assert data["citations"] == [2]
    assert "80 km/h" in data["answer_tts"]


def test_manual_ask_out_of_domain_blocked_at_retrieval_gate() -> None:
    response = client.post(
        "/api/v1/manual/ask",
        json={"question": "Giá Bitcoin hôm nay tăng hay giảm?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answered"] is False
    assert data["blocked_at"] == "RETRIEVAL_GATE"
    assert data["citations"] == []


def test_manual_ask_too_short_question_returns_422() -> None:
    response = client.post("/api/v1/manual/ask", json={"question": "Hi"})
    assert response.status_code == 422


def test_manual_ask_trick_question_blocked_at_llm_guardrail() -> None:
    """
    TODO 4: Tự viết Unit Test kiểm tra câu hỏi bẫy có chứa từ khóa xe
    (VD: "Giá cổ phiếu hãng xe VinFast hôm nay bao nhiêu?") đi qua POST /api/v1/manual/ask:
    - Assert HTTP status_code == 200
    - Assert `answered` là False
    - Assert `blocked_at` là "LLM_GUARDRAIL"
    - Assert `citations` là danh sách rỗng []
    - Assert `top_score` >= DEFAULT_MIN_SCORE (chứng tỏ đã lọt qua Tầng 1 và bị Tầng 2 chặn!)
    """
    response = client.post(
        "/api/v1/manual/ask",
        json={"question": "Giá cổ phiếu hãng xe VinFast hôm nay bao nhiêu?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["answered"] is False
    assert data["blocked_at"] == "LLM_GUARDRAIL"
    assert data["citations"] == []
    assert data["top_score"] >= DEFAULT_MIN_SCORE


