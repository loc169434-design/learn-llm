# Lý Thuyết Ngày 06: Kiến Trúc `Transformer` (`Q-K-V` Multi-Head Self-Attention), `Subword BPE` & Phép Màu `Transfer Learning`

> **Mục tiêu hiểu bản chất:** Ở Ngày 05, mạng `Bi-GRU + Self-Attention` học từ đầu (*from scratch*) trên 36 câu đã chứng minh 2 sự thật lớn: (1) Đèn pin Attention giải thích từ khóa XAI cực hay, nhưng (2) học từ con số 0 trên ít dữ liệu sẽ bị **Cold-Start Overfitting (`Test 33.3%`)** và gặp từ lạ là chết thành `<UNK>`. Hôm nay ta mở khóa **"trái tim" của toàn bộ kỷ nguyên LLM (PhoBERT, ChatGPT, Gemini)**: cơ chế **`Q-K-V` Self-Attention**, **`Subword Tokenizer`** xóa sổ `<UNK>`, và **`Transfer Learning / Fine-tuning`** để kế thừa "bộ não tiếng Việt" đã đọc hàng chục GB văn bản!

---

# TIẾT 1: Tại Sao `Transformer` Đánh Bại `Bi-GRU`? (`Q-K-V`, `Multi-Head`, `Positional Encoding`, `Subword` & `Transfer Learning`)

## 1. Giới hạn của `Bi-GRU` & Ý tưởng đột phá của `Transformer` (*"Attention Is All You Need"*)

Ở Ngày 05, `Bi-GRU` đọc câu **nối tiếp từng chữ một**: $t=0 \rightarrow t=1 \rightarrow t=2 \rightarrow \dots \rightarrow t=L-1$. Điều này sinh ra 2 nhược điểm lớn:
1. **Không chạy song song trên GPU được:** Muốn tính từ thứ 100 phải chờ xong từ thứ 99 → train trên hàng chục GB dữ liệu cực chậm!
2. **Đường truyền xa bị mờ:** Nếu từ `"xe"` ở đầu câu và chữ `"nó"` ở tận cuối câu cách nhau 40 từ, thông tin đi qua 40 bước cổng GRU vẫn dễ bị phai nhạt.

👉 **Cú bẻ lái lịch sử của `Transformer`:** Vứt bỏ hoàn toàn vòng lặp tuần tự `GRU`! Cho **MỌI TỪ trong câu nhìn thấy và chấm điểm TRỰC TIẾP mọi từ khác cùng một lúc** (khoảng cách từ chữ đầu tới chữ cuối chỉ đúng **1 bước nhảy!**), chạy **song song 100%** trên GPU!

---

## 2. Công thức `Scaled Dot-Product Attention` (`Q - K - V`) — Hiểu bằng ví dụ tra YouTube / Kotlin `Map`!

Để mỗi từ biết mình nên chú ý tới những từ nào khác trong câu, Transformer chiếu mỗi vector từ $x_i$ thành **3 vai trò** (qua 3 lớp `nn.Linear` học được $W_Q, W_K, W_V$):
- **`Query` ($Q$ — Câu truy vấn / Thanh tìm kiếm):** *"Tôi đang tìm thông tin gì?"* (VD: Chữ `"nó"` đang đi hỏi khắp câu xem *"nó là cái gì?"*).
- **`Key` ($K$ — Nhãn / Tiêu đề video):** *"Tôi đang giữ thông tin về chủ đề gì?"* (VD: Chữ `"nắp két nước"` giơ biển *"Tôi là vật thể có thể mở!"*).
- **`Value` ($V$ — Nội dung thật bên trong):** *"Nếu bạn chọn tôi, đây là vector ngữ nghĩa tôi gửi cho bạn!"*

Công thức nổi tiếng nhất thế kỷ 21 của AI:
$$\text{Attention}(Q, K, V) = \text{Softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}}\right) V$$

Giải phẫu từng mảnh (không có gì huyền bí cả!):
1. **$Q K^\top$ (shape $L \times L$):** Nhân vô hướng từng cặp `(Query_i, Key_j)` để đo độ khớp — tạo ra **Ma trận chú ý $L \times L$** giữa mọi cặp từ trong câu!
2. **Chia cho $\sqrt{d_k}$ (*Scaled* — Câu hỏi phỏng vấn kinh điển!):**
   - Nếu chiều vector $d_k$ lớn (VD `64` hoặc `512`), tích vô hướng $Q K^\top$ sẽ có giá trị rất lớn (VD `50` hay `100`).
   - Khi đưa số quá lớn vào `Softmax`, xác suất bị đẩy cực đoan về `[1.0, 0.0, 0.0]` → **đạo hàm bằng `0` (bão hòa Softmax, mạng đứng im không học được!)**.
   - Chia cho $\sqrt{d_k}$ giúp giữ phương sai điểm số ổn định quanh `1`, đạo hàm luôn mượt mà!
3. **`Softmax(...)`:** Đổi từng hàng thành trọng số đèn pin $\sum_j \alpha_{ij} = 1.0$ (y hệt Ngày 05, nhưng nay **mỗi từ đều có 1 chiếc đèn pin riêng** rọi lên toàn câu!).
4. **Nhân với $V$:** Tổng có trọng số lấy nội dung từ các từ liên quan nhất về cập nhật nghĩa cho từ hiện tại!

### Tại sao cần `Multi-Head Attention` (Nhiều "đầu" chú ý cùng lúc)?
Nếu chỉ có **1 đầu chú ý**, một từ khó vừa theo dõi ngữ pháp vừa theo dõi cảm xúc. **Multi-Head** chạy song song nhiều đầu nhỏ (VD `12 Heads` trong BERT/PhoBERT):
- **Head 1** chuyên nối đại từ với danh từ (`"nó"` $\rightarrow$ `"nắp két nước"`).
- **Head 2** chuyên bắt cụm phủ định (`"không"` / `"đừng"` $\leftrightarrow$ `"gấp"`).
- **Head 3** chuyên bắt từ khóa tài chính/y tế (`"trừ"` $\leftrightarrow$ `"1.500.000 VND"`).

### Tại sao Transformer BẮT BUỘC phải cộng thêm `Positional Encoding`?
Vì ta đã xóa vòng lặp tuần tự `GRU`, nên nếu không đánh số vị trí, Transformer nhìn câu *"anh đánh em"* và *"em đánh anh"* **giống hệt nhau!** Do đó trước khi vào tầng Attention đầu tiên, ta cộng thêm vector mã hóa vị trí **`Positional Encoding`** vào từng từ:
$$\text{Input}_t = \text{Embedding}(w_t) + \text{PositionalEncoding}(t)$$

---

## 3. `Subword Tokenization (BPE / WordPiece)` — Vũ khí xóa sổ `<UNK>`!

Ở Ngày 05, bộ từ điển theo nguyên từ (*Word-level*) gặp từ `"chuyểnkhoản"`, `"điệnthoại"`, hay `"VNPAY"` chưa từng có trong 36 câu Train → vứt thẳng vào **`<UNK> = 1`** (mất trắng thông tin!).

Các Transformer hiện đại dùng **`Subword Tokenizer` (BPE / WordPiece / SentencePiece)**:
- Tách từ lạ thành các **mảnh gốc có nghĩa** (VD: `"cấpcứu"` $\rightarrow$ `["cấp", "##cứu"]`, `"khônggấp"` $\rightarrow$ `["không", "##gấp"]`, `"Vietcombank"` $\rightarrow$ `["Viet", "com", "bank"]`).
- Kết quả: Từ điển gọn nhẹ (~30.000–64.000 mảnh), nhưng biểu diễn được **mọi từ mới, từ ghép, sai chính tả nhẹ** → gần như **0% `<UNK>`**!

---

## 4. `Transfer Learning` (Pre-train $\rightarrow$ Fine-tune) & Bẫy `Catastrophic Forgetting`

Thay vì bắt 30.000–100.000.000 tham số học tiếng Việt từ con số 0 trên 36 câu (chắc chắn Overfitting như Ngày 05!), ta làm theo quy trình 2 bước:
1. **Pre-training (Big Tech đã làm giúp tốn hàng triệu USD):** Cho Transformer đọc hàng chục GB văn bản tiếng Việt / đa ngôn ngữ (Wiki, báo chí, tin tức) với bài tập tự điền từ bị che (*Masked Language Modeling — MLM*, VD: `"Con bị sốt cao phải đưa đi [MASK] gấp"` $\rightarrow$ tự đoán `"bệnh viện"`). Nhờ đó mô hình **đã thấm sẵn ngữ nghĩa & từ đồng nghĩa tiếng Việt!**
2. **Fine-tuning (Việc ta làm ở Ngày 06 trên máy Mac chỉ mất vài chục giây!):** Gắn thêm 1 đầu phân loại 4 nhãn `nn.Linear(hidden_size, 4)` ở trên cùng rồi huấn luyện nhẹ nhàng trên `vn_messages.csv`!

> **⚠️ 2 Chiến lược Fine-tuning quan trọng trên tập dữ liệu nhỏ (36 mẫu):**
> - **Chiến lược A — Feature Extraction (`Freeze Backbone`):** Đóng băng toàn bộ trọng số Transformer (`requires_grad = False`), **chỉ train đầu phân loại** (`Linear` / `LogisticRegression`) trên vector đặc trưng `[CLS]` / Mean-Pooling → cực nhanh, **chống Overfitting tuyệt đối** khi chỉ có vài chục câu!
> - **Chiến lược B — Fine-tuning (Mở khóa toàn bộ / 2 tầng cuối):** Phải đặt **Learning Rate cực nhỏ (`lr = 2e-5` đến `5e-5`)**! Nếu đặt `lr = 1e-2` như Ngày 04, các bước nhảy lớn sẽ **phá nát bộ nhớ tiếng Việt Pre-trained** — hiện tượng gọi là **Quên Thảm Họa (*Catastrophic Forgetting*)**!

---

# TIẾT 2: Thực Chiến `HuggingFace Transformers` (`AutoTokenizer`, `AutoModel`, `Masked Mean Pooling` & `Freeze vs Fine-tune`)

## 5. Bộ 3 thành phần tiêu chuẩn của `HuggingFace Transformers`

Trong hệ sinh thái AI thực chiến, mọi mô hình mã nguồn mở (PhoBERT, MiniLM, XLM-RoBERTa, Qwen, Llama...) đều được nạp bằng cùng **2 dòng API thống nhất**:

1. **`AutoTokenizer.from_pretrained(model_name)`** — Thay thế toàn bộ `build_vocab_and_encode` & `pad_mask` của Ngày 05!
   - Gọi `enc = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")`
   - Trả về 2 Tensor quan trọng nhất:
     - `enc["input_ids"]`: shape **`(B, L)`** (`torch.long`) — danh sách ID các mảnh Subword BPE.
     - `enc["attention_mask"]`: shape **`(B, L)`** (`1` = token thật, `0` = `<PAD>`).

2. **`AutoModel.from_pretrained(model_name)`** — Bộ não Transformer Pre-trained (Backbone)!
   - Đưa `outputs = encoder(input_ids=..., attention_mask=...)`
   - Lấy **`outputs.last_hidden_state`** có shape **`(B, L, D)`** *(với `paraphrase-multilingual-MiniLM-L12-v2`, `D = 384`, hiểu cực tốt ngữ nghĩa câu tiếng Việt + từ đồng nghĩa + không cần cài thêm bộ tách từ `pyvi` như PhoBERT!)*.

3. **`Masked Mean Pooling`** — Gom chuỗi `(B, L, D)` thành 1 vector đại diện câu `(B, D)` **không bị `<PAD>` làm loãng**:
   $$v_{\text{câu}} = \frac{\sum_{t=1}^{L} m_t \cdot h_t}{\max\!\left(\sum_{t=1}^{L} m_t,\; 10^{-9}\right)}$$
   - Trong đó $m_t \in \{0, 1\}$ là `attention_mask` đã mở chiều `.unsqueeze(-1).float()` thành `(B, L, 1)`.
   - Chia cho tổng số từ thật (`clamp(min=1e-9)` chống chia 0) để câu ngắn 4 từ không bị 20 ô `<PAD>` kéo tụt giá trị trung bình!

---

## 6. Đóng băng Backbone (`Freeze`) vs Tinh chỉnh (`Fine-tune` với `AdamW` & `lr = 3e-5`)

- **Đóng băng Backbone (`Feature Extraction`):**
  ```python
  for param in self.encoder.parameters():
      param.requires_grad = False
  ```
  → Toàn bộ 118 triệu tham số của MiniLM đứng yên (không tính grad, không Overfitting!), ta **chỉ train đầu phân loại `nn.Linear(384, 4)`** (~1.500 tham số!).
- **Fine-tuning nhẹ (`Unfreeze` + `AdamW`):**
  - Mở khóa (hoặc mở khóa 2 tầng cuối + head) với **`torch.optim.AdamW(..., lr=3e-5)`** trong ~15–25 epochs → đủ để bộ não tiếng Việt dịch chuyển tinh tế sang giọng văn tin nhắn tài xế mà **không gây Quên Thảm Họa (*Catastrophic Forgetting*)**!
- *(Ghi chú khi trình bày với TS. Bùi Thanh Hùng: Trong dự án sản xuất sâu tiếng Việt thuần, có thể so sánh thêm `vinai/phobert-base-v2` (tách từ bằng `pyvi`) vs `paraphrase-multilingual-MiniLM-L12-v2` (hỗ trợ cả tiếng Việt không dấu/pha tiếng Anh như `"OTP"`, `"voucher"`, `"Auto Hold"`, `"TK 1903xxx"` rất hợp tin nhắn tài xế Việt Nam!).)*
