# Lý Thuyết Bài 23: Hệ Thống RAG Chống Bịa 2 Tầng (`2-Layer Guardrails`), Hiệu Chuẩn Ngưỡng `min_score` & Đóng Gói FastAPI cho Android `DriveSafeAI`

> **Mục tiêu hiểu bản chất:** Ở Bài 22 (`lesson22.py`), ta phát hiện một hiện tượng thực nghiệm cực kỳ đắt giá: với `min_score = 0.55`, câu ngoài lề *"Giá Bitcoin hôm nay tăng hay giảm?"* **vẫn lọt qua tầng Retrieval** (đạt điểm Cosine ~`0.57`) khiến RAG Eval chỉ đạt `4/5 (80%)` và tốn oan 1 lần gọi Gemini! Bài 23 giải thích **tại sao lại bị lọt**, cách **hiệu chuẩn ngưỡng `min_score` bằng khoa học** để đạt `5/5 (100%)`, và cách đóng gói RAG thành **Production FastAPI Endpoint** (`POST /api/v1/manual/ask`) chuẩn cho App Android gọi bằng Retrofit.

---

# TIẾT 1: Kiến Trúc Khiên 2 Tầng (`2-Layer Guardrails`), Hiệu Chuẩn `min_score` & Hợp Đồng API Cho Android

## 1. Tại sao câu *"Giá Bitcoin"* chẳng liên quan gì tới ô tô mà vẫn có Cosine `~0.57`?

Nhiều người mới làm AI lầm tưởng rằng 2 câu hoàn toàn không liên quan thì Cosine Similarity phải bằng **`0.0`**. Thực tế trong không gian vector **3.072 chiều** của các mô hình Embedding hiện đại (`gemini-embedding-001`):
- Các câu cùng là **tiếng Việt**, cùng có dạng **câu hỏi thực tế** đều bị gom vào một "nón không gian" chung → **độ tương đồng nền (Baseline Cosine Floor)** giữa 2 câu tiếng Việt bất kỳ thường đã nằm quanh **`0.45 – 0.58`**!
- Vì vậy, đặt `min_score = 0.55` chẳng khác nào **xây tường rào cao bằng đầu gối**: câu *"Giá Bitcoin hôm nay tăng hay giảm?"* (điểm `~0.57`) dễ dàng bước qua Tầng 1!
- **Hậu quả trên Production:** Dù Tầng 2 (Prompt của Gemini) vẫn tỉnh táo từ chối được, bạn đã **lãng phí 1 lần gọi LLM (~800ms độ trễ + tốn tiền token)** cho một câu hỏi đáng lẽ phải chặn đứng từ RAM trong **2ms với giá \$0**!

---

## 2. Hiệu Chuẩn Ngưỡng `min_score` Bằng Khoa Học (*Threshold Calibration & Safety Margin*)

Giống hệt tư duy **lề an toàn rộng nhất (Margin)** của SVM ở Ngày 02 và cuộc giằng co **Precision vs Recall**, kỹ sư AI không đoán mò `min_score` mà chạy **Threshold Sweep** trên tập Eval (`EVAL_CASES`):
1. Đo điểm Cosine cao nhất (`max_score`) của từng câu **Trong phạm vi (`In-Domain`)**:
   - VD: Lốp dự phòng (`0.78`), Quá nhiệt nước làm mát (`0.76`), Rửa xe Auto Hold (`0.73`) → Đáy thấp nhất **`min_in = 0.73`**.
2. Đo điểm Cosine cao nhất của từng câu **Ngoài phạm vi (`Out-of-Domain`)**:
   - VD: Bún bò Huế (`0.50`), Giá Bitcoin (`0.57`) → Đỉnh cao nhất **`max_out = 0.57`**.
3. **Chọn ngưỡng tối ưu nằm chính giữa "Khoảng Trống An Toàn" (`(0.57, 0.73)`):**
   $$\text{min\_score}^* = \frac{\max_{\text{out}} + \min_{\text{in}}}{2} \approx \frac{0.57 + 0.73}{2} = \mathbf{0.65}$$
   - Mọi câu ngoài lề (`<= 0.57`) bị **chặn sạch ở Tầng 1 (`2ms`, `\$0`)** → `Refusal Accuracy = 100%`.
   - Mọi câu sổ tay thật (`>= 0.73`) vẫn **vượt rào dư dả** (`0.08` lề an toàn) → `In-Domain Recall = 100%`.
   - Tổng điểm RAG Eval nhảy thẳng từ **`4/5 (80%)` → `5/5 (100%)`**!

---

## 3. Kiến Trúc "Khiên 2 Tầng" (*Defense-in-Depth*) Cho Câu Hỏi Bẫy

Chuyện gì xảy ra nếu tài xế hỏi một câu **ngoài lề nhưng cố tình có chứa từ khóa ô tô**, ví dụ: *"Giá cổ phiếu hãng xe VinFast hôm nay bao nhiêu?"*?
- Vì có từ `"xe"`, điểm Cosine có thể vọt lên `0.66` và **lọt qua Tầng 1**!
- Lúc này **Tầng 2 (`Structured Output Guardrail`)** ra tay: thay vì trả về 1 đoạn văn bản tự do khiến App Android phải viết `if ("xin lỗi" in answer)` rất dễ vỡ, Backend ép Gemini trả đúng **Pydantic Contract (`ManualRagResponse`)**:
  - `answered: bool` — `True` nếu sổ tay thực sự có thông tin, `False` nếu không có.
  - `answer_tts: str` — Câu trả lời tiếng Việt ngắn gọn (< 35 từ) để `CarSpeechSpeaker` đọc thẳng qua loa xe.
  - `citations: list[int]` — Chỉ số các đoạn sổ tay trích dẫn (VD `[2, 3]`), rỗng `[]` khi `answered = False`.
  - `blocked_at: Literal["NONE", "RETRIEVAL_GATE", "LLM_GUARDRAIL"]` — Ghi rõ bị chặn ở tầng nào để log giám sát (Observability)!

---

## 4. Từ Script (`lesson22.py`) Lên Production FastAPI Cho Android Retrofit

| Thành phần trong `lesson22.py` (Script) | Nâng cấp Production (`lesson23.py` / `backend/`) | Tương đương trong Android Kotlin |
| :--- | :--- | :--- |
| Gọi `load_or_build_vector_index()` trong `main` | Nạp Index **đúng 1 lần** khi khởi động server (`lifespan` / `@lru_cache`) giữ sẵn trong RAM | `@Singleton` Repository của Hilt / Dagger |
| Gọi thẳng `embed_texts` & `genai.Client` | Bọc sau `Protocol` (`ManualRagService`) và inject bằng `Depends(...)` | `interface ManualRagRepository` + DI |
| Trả `dict` tự do `{"answer": ..., "sources": ...}` | Ép cứng `response_model=ManualRagResponse` (Pydantic v2) | `@Serializable data class ManualRagDto` cho Retrofit |
| Chạy thật tốn quota mỗi lần test | `app.dependency_overrides` + `MockManualRagService` trong `pytest` (`0.05s`, `\$0`) | Fake Repo / `MockWebServer` trong Unit Test |

> **Chú ý cho Tiết 2 (Thực hành code):** Sau khi nắm chắc cơ chế Khiên 2 Tầng và làm xong Quiz Tiết 1, ta sẽ tự tay code `lesson23.py` (gồm hàm quét ngưỡng `calibrate_min_score`, endpoint FastAPI `POST /api/v1/manual/ask` dùng DI + Structured Output, và bộ Unit Test `pytest` không tốn tiền API!).
