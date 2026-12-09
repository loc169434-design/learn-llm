# Bảng Theo Dõi Tiến Độ Hàng Ngày (`PROGRESS_TRACKER.md`)

Cập nhật file này mỗi khi hoàn thành 1 ngày để giữ mạch kiến thức và lưu lại các con số thực nghiệm (dùng làm bảng kết quả cuối kỳ trình thầy Hùng).

---

## Trạng Thái Hiện Tại
- **Ngày đã hoàn thành:** `Ngày 05 — day05_bigru_and_self_attention` (✅ Pass 100% `lab05_bigru_attention.py` trên GPU `mps`: XAI Đèn pin Attention rọi chính xác 3/3 câu mới `'bệnh' 82.7%`, `'tài'+'khoản' 99.8%`, `'mua' 88.7%`, đồng thời chứng minh thực nghiệm hiện tượng *Data Hungry / Cold-Start Overfitting* khi train `nn.Embedding + Bi-GRU` từ đầu trên 36 câu: `Train 100% / Test 33.3%`!).
- **Đang học (09/12/2026):** `Ngày 06 — day06_finetune_transformer_vn` (✅ Đã cài `transformers 5.20.2`, xong Lý thuyết Tiết 1 + Tiết 2 `THEORY_DAY06.md`, sổ tay tiếng Việt dễ hiểu `GIAI_THICH_DE_HIEU_DAY06.md` & mô phỏng `visual_day06_transformer_qkv.html`; ⏳ Kế tiếp: tạo & tự code `lab06_finetune_transformer.py`!).

---

## Nhật Ký 14 Ngày Luyện Lý Thuyết & Thực Nghiệm Code

| Ngày | Chủ đề & Thư mục | Bản chất lý thuyết cần nắm vững | Trạng thái Code | Kết quả thực nghiệm ghi nhận |
| :--- | :--- | :--- | :---: | :--- |
| **Day 01** | `day01_tfidf_and_vn_text` | Tokenization, chuẩn hóa không dấu/viết tắt, công thức gốc `TF`, `IDF`, `TF-IDF` & `Cosine Similarity` | ✅ Hoàn thành | Ma trận TF-IDF `48 x 484`; Twin Search câu không dấu *"anh oi con sot cao dua di bv cap cuu gap"* khớp Top-3 đều `[URGENT]` (Top-1 `score=0.709`). Phát hiện nhiễu IDF từ không dấu chưa chuẩn hóa (`'di'`: `3.7932`). |
| **Day 02** | `day02_ml_classifiers_and_metrics` | Decision Boundary, Overfitting/Underfitting, Precision / Recall / F1-Score / Confusion Matrix | ✅ Hoàn thành | Split `36 Train / 12 Test` (`384` features, chống Data Leakage). **Linear SVM vô địch:** `Test Acc=83.3%`, `Macro-F1=0.831`, `URGENT Recall=100%` (`3/3`), đoán đúng `3/3` câu mới; Logistic Regression `Macro-F1=0.757`; Random Forest bị Overfitting nặng (`Train 100%` vs `Test 33.3%`, `URGENT Recall=0%`). |
| **Day 03** | `day03_loss_and_gradient_descent` | Hàm mất mát `Cross-Entropy Loss`, đạo hàm & `Gradient Descent`, vai trò của `Learning Rate` | ✅ Hoàn thành | Model Softmax Regression **tự viết bằng NumPy thuần** (`0` dòng `sklearn.fit`): Loss giảm mượt `1.3863 (Ep 1) -> 0.3831 (Ep 50) -> 0.0849 (Ep 200)`; đạt **`Train Acc=100.0%`, `Test Acc=83.3%`, `Macro-F1=0.831`** (ngang Linear SVM Ngày 02!). Thử nghiệm LR (50 ep): `lr=0.05` bò chậm (`1.3163`), `lr=1.5` mượt (`0.3831`), `lr=50.0` lao cực mạnh (`0.0004`). |
| **Day 04** | `day04_pytorch_mlp_and_backprop` | PyTorch Tensor, hàm phi tuyến `ReLU`/`GELU`, `Backpropagation` trên GPU Apple Silicon (`mps`) | ✅ Hoàn thành | Chạy trên **GPU `mps` (PyTorch `2.14.1`)**. Ablation 120 ep: `LINEAR` (`Loss 1.3922->0.0122`), `ReLU` (`1.3910->0.0162`), `GELU` (`1.3913->0.0195`) đều đạt **`Train 100.0%`, `Test Acc=83.3%`, `Macro-F1=0.831`, `URGENT Recall=100.0%`** (*phát hiện khoa học:* vì `384 chiều >> 36 mẫu`, dữ liệu TF-IDF đã tách tuyến tính được!). Dự đoán đúng `3/3` câu mới: `URGENT 99.8%`, `BANKING 85.6%`, `SPAM 79.6%`. |
| **Day 05** | `day05_bigru_and_self_attention` | Thứ tự chuỗi trong `Bi-GRU`, công thức trọng số `Self-Attention` ($\alpha_i$) giải thích từ khóa | ✅ Hoàn thành | Chạy trên **GPU `mps`**: `Vocab=386`, `Loss 1.3947->0.0004`, **`Train 100.0%` vs `Test 33.3%` (`Macro-F1=0.250`, `URGENT Recall=0.0%`)** — chứng minh thực nghiệm kinh điển mạng chuỗi ~30K tham số học `nn.Embedding` từ đầu (*from scratch*) bị **Cold-Start Overfitting** nặng trên 36 câu Train! Đèn pin XAI Attention hoạt động cực đẹp trên `3/3` câu demo: `URGENT 100%` (`'bệnh' 82.7%`, `'viện' 8.9%`), `BANKING 100%` (`'tài' 62.9%`, `'khoản' 36.9%`), `SPAM 99.8%` (`'mua' 88.7%`). → Tiền đề bắt buộc sang **Transfer Learning (Ngày 06)**! |
| **Day 06** | `day06_finetune_transformer_vn` | Cơ chế `Transformer` & `Transfer Learning`, tự Fine-tune model tiếng Việt | ⏳ Đang học (Xong Lý thuyết) | Đã cài `transformers 5.20.2`, xong `THEORY_DAY06.md` + `GIAI_THICH_DE_HIEU_DAY06.md` + `visual_day06_transformer_qkv.html`; sẵn sàng code `lab06_finetune_transformer.py` |
| **Day 07** | `day07_model_export_and_latency` | Lượng tử hóa `Quantization`, xuất `.onnx` / `.pt`, đo tốc độ Local (`ms`) vs Cloud API | ⬜ Chưa mở | — |
| **Day 08** | `day08_cielab_saliency_autocrop` | Hệ màu `CIE-LAB`, ngưỡng tự động `Otsu`, `Image Moments` cắt vùng `Local Patch` | ⬜ Chưa mở | — |
| **Day 09** | `day09_train_vision_mobilenet` | Tích chập `CNN`, bẫy học vẹt nền *"Clever Hans"*, train `MobileNetV3` (Global vs Global+Local) | ⬜ Chưa mở | — |
| **Day 10** | `day10_explainable_ai_gradcam_twins` | Giải thích hộp đen `Grad-CAM` Heatmap trên ảnh & đối chiếu ca lịch sử `Twin Cases XAI` | ⬜ Chưa mở | — |
| **Day 11** | `day11_rule_structured_rag` | Cắt chunk cấu trúc `[Chủ đề - Điều kiện - Hành động]` & lọc ngưỡng `min_score` chống bịa | ⬜ Chưa mở | — |
| **Day 12** | `day12_uncertainty_and_clarification` | Đo độ bất định `Entropy / Confidence` & sinh câu hỏi làm rõ khi thông tin mơ hồ | ⬜ Chưa mở | — |
| **Day 13** | `day13_ablation_study_and_fastapi` | Thiết kế bảng `Ablation Study` chuẩn bài báo khoa học & tích hợp vào FastAPI | ⬜ Chưa mở | — |
| **Day 14** | `day14_final_paper_report_and_demo` | Hoàn thiện Báo cáo Thực nghiệm gửi thầy Hùng + Demo End-to-End trên Android | ⬜ Chưa mở | — |

---

## Câu Hỏi Tự Kiểm Tra Sau Mỗi Ngày (Hiểu Bản Chất = Trả Lời Được Không Cần Nhìn Sách)
- **Sau Ngày 01:**
  1. Tại sao nếu chỉ đếm số lần xuất hiện của từ (`TF`), các từ vô thưởng vô phạt như *"là"*, *"của"*, *"anh"*, *"ơi"* lại lấn át các từ quyết định như *"cấp cứu"* hay *"OTP"*?
  2. Hàm $\log\left(\frac{N}{\text{DF}(t)}\right)$ trong `IDF` làm nhiệm vụ "thưởng" hay "phạt" những từ xuất hiện ở hầu hết mọi tin nhắn?
  3. Tại sao khi người Việt nhắn tin không dấu viết tắt (`"ck 500k gap"`), nếu không có bước chuẩn hóa viết tắt trước khi tính vector thì máy sẽ coi `"ck"` và `"chuyển khoản"` là hai từ hoàn toàn xa lạ?
