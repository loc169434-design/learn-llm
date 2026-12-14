# NHẬT KÝ HỌC TẬP & LỘ TRÌNH CHUYỂN HƯỚNG MOBILE + AI

## 1. Mục tiêu cá nhân
- **Hồ sơ:** Mobile Developer (Android / Kotlin) kinh nghiệm 3-5 năm, nghiệp vụ Fintech / Ngân hàng.
- **Mục tiêu:** Chuyển hướng sang Mobile + AI Engineer / Backend AI (Target lương: 28 - 33 triệu).
- **Chiến lược:** Vừa học vừa xây dựng project thực chiến (Backend AI + App Android Automation ô tô `DriveSafeAI`), có test tự động, sổ tay phỏng vấn và sync qua Git để học liền mạch giữa máy công ty và máy ở nhà.

---

## 2. Tiến độ hiện tại (Cập nhật: 14/12/2026)

### ✅ Đã hoàn thành
- **Bài 1 – 12:** Python cơ bản, JSON, Pydantic, HTTP Client, FastAPI CRUD + `pytest` (`main.py`, `test_main.py` — 8/8 pass).
- **Bài 13 – 14:** Pandas phân tích, làm sạch dữ liệu, `pd.merge` và `groupby().agg()` (`lesson13.py`, `lesson14.py`).
- **Bài 15:** Nối Pandas vào FastAPI & đóng gói JSON Prompt (`lesson15.py`).
- **Bài 16:** Gọi Google Gemini API (`google-genai`, `gemini-flash-lite-latest`) + bảo mật `.env` (`lesson16.py`).
- **Bài 17:** Structured Output (`response_schema` + Pydantic `CarCommandPlan`) cho Android Car Co-Pilot (`lesson17.py`).
- **Bài 18:** Streaming Server-Sent Events (`text/event-stream`) & `AsyncIterator` + `yield` (`lesson18.py`).
- **Bài 19:** Function Calling / Tool Use (`client.chats.create` + Pandas tools `add_car_expense`, `get_expense_summary`) (`lesson19.py`).
- **Bài 20:** Embeddings (`gemini-embedding-001`, 3072 chiều) & Semantic Search bằng Cosine Similarity (`lesson20.py`).
- **Bài 21:** Chunking có gối đầu (`overlap`) & Full RAG Pipeline (`lesson21.py` — lọc ngưỡng `min_score=0.55`, trích dẫn `[Đoạn #...]`, chặn đứng câu hỏi ngoài lề `NGUỒN: []`).
- **Bài 22:** Local Vector Store (`.json` + `.npy` nhị phân, nạp lại `0 API calls`) & RAG Evaluation tự động (`lesson22.py` — đạt `4/5 (80%)`, phát hiện thực nghiệm ngưỡng `min_score=0.55` để lọt câu *"Giá Bitcoin"* qua tầng Retrieval nhưng bị lớp Guardrail thứ 2 ở Gemini Prompt chặn lại thành công!).
- **Bài 23:** Khiên RAG 2 Tầng (`RETRIEVAL_GATE` + `LLM_GUARDRAIL`), Hiệu chuẩn ngưỡng khoa học (`calibrate_min_score`: `max_out=0.5558`, `min_in=0.7634` → `optimal_threshold=0.6596`, `safety_margin=±0.1038`) & Đóng gói Production FastAPI `POST /api/v1/manual/ask` dùng Singleton `@lru_cache`, `Protocol` + `Depends`, Structured Output (`LlmRagDraft` → `ManualRagResponse`) & Unit Test mock (`$0` API cost) (`lesson23.py`, `test_lesson23.py` — **`21/21` pytest pass trong `0.35s`**; chạy thật chặn đứng cả *"Giá Bitcoin"* `0.5558` lẫn câu bẫy *"Giá cổ phiếu hãng xe VinFast"* `0.5612` ngay từ Tầng 1!).
- **Dự án thực chiến `DriveSafeAI` (`~/AndroidStudioProjects/DriveSafeAI` + `backend/`):**
  - **Module 1 (Backend AI):** Hoàn thiện `backend/` (`triage` & `compose-reply`) + `pytest` mock Gemini (5/5 pass).
  - **Module 2 (Android Notification Collector):** `CarNotificationListenerService` + `NotificationBatchDebouncer` (4s, `Mutex`, test bằng VirtualTime) + MVI Dashboard.
  - **Module 3 (Silent Reply & Audio Ducking):** `CarSpeechSpeaker` (`AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK`), `CarVoiceRecognizer` (`vi-VN`), `SilentReplySender` (`RemoteInput` + `PendingIntent` IPC).
  - Tài liệu phỏng vấn chi tiết: [docs/INTERVIEW_PLAYBOOK.md](docs/INTERVIEW_PLAYBOOK.md).

---

### ⏳ Đang làm (Cập nhật: 14/12/2026)
1. **Phòng thí nghiệm Tự Train AI & Nghiên cứu trình TS. Bùi Thanh Hùng (`ai_research_lab/` + `research_thay_hung/`):**
   - Đã tổng hợp toàn bộ công trình nghiên cứu của thầy trong [research_thay_hung/README.md](research_thay_hung/README.md).
   - **Lộ trình 14 ngày hiểu bản chất lý thuyết & tự train model:** Theo dõi tại [ai_research_lab/PROGRESS_TRACKER.md](ai_research_lab/PROGRESS_TRACKER.md).
   - **Sổ tay cú pháp tra cứu nhanh:** [docs/PYTHON_VS_KOTLIN_CHEATSHEET.md](docs/PYTHON_VS_KOTLIN_CHEATSHEET.md) *(đối chiếu đầy đủ cú pháp Kotlin ↔ Python / NumPy / Pandas / FastAPI)*.
   - **Bảo tàng mô phỏng web trực quan (chạy offline):** [ai_research_lab/VISUAL_LAB_HUB.html](ai_research_lab/VISUAL_LAB_HUB.html) *(mở trực tiếp trên trình duyệt: Ngày 01 TF-IDF, Ngày 02 Decision Boundary & Confusion Matrix, Ngày 03 Gradient Descent & Softmax)*.
   - **✅ Đã hoàn thành Ngày 01 (`day01_tfidf_and_vn_text`):** Pass 100% `lab01_tfidf_from_scratch.py` (ma trận TF-IDF `48 x 484`, Twin Search câu không dấu khớp Top-3 `[URGENT]`, Top-1 `score=0.709`).
   - **✅ Đã hoàn thành Ngày 02 (`day02_ml_classifiers_and_metrics`):** Pass 100% `lab02_ml_classifiers.py` — **Linear SVM vô địch** (`Test Acc=83.3%`, `Macro-F1=0.831`, `URGENT Recall=100%`), Logistic Regression (`Macro-F1=0.757`), Random Forest Overfitting (`Train 100% / Test 33.3%`).
   - **✅ Đã hoàn thành Ngày 03 (`day03_loss_and_gradient_descent`):** Pass 100% `lab03_gradient_descent_from_scratch.py` bằng NumPy thuần (`0` dòng `sklearn.fit`): Loss giảm mượt `1.3863 -> 0.3831 -> 0.0849`, đạt `Test Acc=83.3%`, `Macro-F1=0.831` ngang ngửa Linear SVM.
   - **✅ Đã hoàn thành Ngày 04 (`day04_pytorch_mlp_and_backprop`):** Pass 100% `lab04_pytorch_mlp.py` trên **GPU Apple Silicon (`mps`, PyTorch `2.14.1`)**. Ablation `LINEAR` / `ReLU` / `GELU` đều đạt `Train Acc=100.0%`, `Test Acc=83.3%`, `Macro-F1=0.831`, `URGENT Recall=100.0%` (khẳng định nguyên lý khoa học: với tập nhỏ 36 mẫu / 384 chiều TF-IDF đã tách tuyến tính được, MLP chưa vượt Linear SVM!). Dự đoán đúng **3/3 câu mới** (`URGENT 99.8%`, `BANKING 85.6%`, `SPAM 79.6%`).
   - **✅ Đã hoàn thành Ngày 05 (`day05_bigru_and_self_attention`):** Pass 100% `lab05_bigru_attention.py` trên **GPU `mps`** (`Vocab=386`, `Loss 1.3947->0.0004`). Đèn pin XAI Self-Attention rọi trúng 3/3 câu mới (`'bệnh' 82.7%`, `'tài'+'khoản' 99.8%`, `'mua' 88.7%`), đồng thời ghi nhận phát hiện thực nghiệm đắt giá: train `nn.Embedding + Bi-GRU` từ đầu trên 36 câu bị **Cold-Start Overfitting (`Train 100% / Test 33.3%`)** → chứng minh tại sao bắt buộc cần **Transfer Learning (Ngày 06)**!
   - **✅ Đã hoàn thành Ngày 06 (`day06_finetune_transformer_vn`):** Pass 100% `lab06_finetune_transformer.py` trên **GPU `mps`** (`paraphrase-multilingual-MiniLM-L12-v2`, fix MPS `attn_implementation="eager"`). **FREEZE Backbone** (`1,540 / 117.6M` tham số) đạt `Test Acc=58.3%`, `Macro-F1=0.554` (vượt Ngày 05 `33.3%` và thắng Full Fine-tune `0.530` trên 36 câu); **bài test 4 câu từ đồng nghĩa mới (có dấu chuẩn) đạt 4/4 (100%!)** (`URGENT 96.6%`, `BANKING 99.2%`, `NORMAL 100.0%`, `SPAM 99.6%`) — đồng thời phát hiện thực nghiệm *Domain Shift* tiếng Việt không dấu/viết tắt!
   - **⏳ Đang làm Ngày 07 (`day07_model_export_and_latency`):** Đã xong lý thuyết (`THEORY_DAY07.md` + `visual_day07_quantization_latency.html`) và **Pass `TODO 1` + `TODO 2`** trong `lab07_export_and_benchmark.py` (nén Symmetric INT8 nhẹ **4.0×** giữ nguyên `Test Acc=83.3%`, `Macro-F1=0.831`, `MAE=0.000875`; xuất file TorchScript độc lập `message_mlp_scripted.pt` chỉ **`106.2 KB`**, `max_diff=0.00e+00`). Còn nốt **`TODO 3` (`benchmark_latency_ms`)** đo độ trễ CPU vs TorchScript vs GPU `mps` vs Cloud Gemini!
2. **Kế tiếp lộ trình GenAI & `DriveSafeAI`:**
   - **✅ Đã hoàn thành Bài 23 (`lesson23.py` + `test_lesson23.py`):** Đạt `21/21` pytest toàn repo + chạy thực nghiệm thật với Gemini thành công 100%.
   - **⏳ Kế tiếp (`Module 4 DriveSafeAI`):** Nối Retrofit từ App Android `DriveSafeAI` vào Backend thật (`triage`, `compose-reply`, `manual/ask`) + `BluetoothCarReceiver` + Dockerize Backend.

---

## 3. Bản đồ đối chiếu kiến thức (Android Kotlin vs Python AI)

| Android (Kotlin) | FastAPI / Python AI | Ghi chú |
| :--- | :--- | :--- |
| `data class User(...)` | `class User(BaseModel):` (Pydantic) | Validate & ép JSON Schema cho Structured Output |
| `suspend fun` + `Flow<String>` + `emit` | `async def` + `AsyncIterator` + `yield` | Stream SSE từng chunk theo thời gian thực |
| `users.filter { ... }` / `groupBy` | `df[df["age"] > 25]` / `df.groupby(...)` | Xử lý & tổng hợp dữ liệu bằng Pandas |
| `MockWebServer` / Fake Repo | `app.dependency_overrides` + Mock | Test API LLM nhanh không tốn tiền quota |
| `NotificationListenerService` | `CarNotificationListenerService` | System-bound service bắt thông báo Zalo/SMS |
| `RemoteInput` + `PendingIntent` | `SilentReplySender` | Trả lời ngầm qua Binder IPC không che bản đồ |

---

## 4. Cách bật lại ở máy tính khác (Về nhà mở Antigravity)
1. Chạy `git pull` (hoặc `git clone`) repo `learn-llm`, chạy `uv sync` và copy `.env` chứa `GEMINI_API_KEY`.
2. Mở thư mục `learn-llm` bằng **Antigravity** (Workspace Skill `.agents/skills/daily-study-tutor/SKILL.md` tự động được nhận diện).
3. Chỉ cần nhắn **"ôn bài"** hoặc **"học tiếp"** — Antigravity sẽ tự đọc file này và bật widget bài tập tương tác + hướng dẫn tiếp đúng điểm đang dừng gần nhất!
