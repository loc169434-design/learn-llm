# Lý Thuyết Ngày 05: Mạng Hồi Quy 2 Chiều (`Bi-GRU`) & Đèn Pin Giải Thích `Self-Attention` (Theo Bài Báo `GARN 2023` Của TS. Bùi Thanh Hùng)

> **Mục tiêu hiểu bản chất:** Từ Ngày 01 đến Ngày 04 (TF-IDF → SVM → NumPy GD → PyTorch MLP), mọi mô hình đều dùng chung **1 kiểu đầu vào gọi là "Túi từ" (*Bag-of-Words / TF-IDF*)**. Hôm nay ta sẽ bóc trần **điểm mù chết người** của TF-IDF, xem cách **`nn.Embedding` + `Bi-GRU`** đọc câu theo đúng **thứ tự 2 chiều như mắt người**, và tự xây lớp **`Self-Attention` ($\alpha_i$)** rọi đèn pin giải thích **vì sao** AI phán nhãn `URGENT` (chuẩn tinh thần *GARN, Journal of Big Data 2023* của TS. Bùi Thanh Hùng!).

---

# TIẾT 1: Điểm Mù "Túi Từ" Của TF-IDF, `nn.Embedding` & Băng Chuyền 2 Chiều `Bi-GRU`

## 1. Thí nghiệm gây sốc: Tại sao TF-IDF & MLP "mù" hoàn toàn trước 2 câu trái nghĩa?

Hãy nhìn 2 tin nhắn Zalo sau đây:
- **Câu A (`NORMAL` — Yên tâm lái xe):** `"con hết sốt rồi không cần cấp cứu"`
- **Câu B (`URGENT` — Dừng xe ngay!):** `"con sốt không hết rồi cần cấp cứu"`

Đếm thử từng từ trong 2 câu:
- Cả Câu A và Câu B đều có **đúng 8 từ giống hệt nhau**: `{"con", "hết", "sốt", "rồi", "không", "cần", "cấp", "cứu"}`!
- Với **TF-IDF (Ngày 01–04)**: nó **xáo trộn toàn bộ từ vào 1 cái túi** rồi chỉ đếm tần suất → Vector của Câu A và Câu B **trùng khít 100%** (`Cosine Similarity = 1.000`)! Dù bạn có tăng MLP lên 10 tầng thì đầu vào giống hệt nhau → đầu ra bắt buộc giống hệt nhau!

👉 **Kết luận sống còn:** Ngôn ngữ là **CHUỖI CÓ THỨ TỰ (Sequence)**, không phải một cái túi lộn xộn! Chữ `"không"` đứng trước `"cần"` khác một trời một vực với `"không"` đứng trước `"hết"`.

---

## 2. Biến Chuỗi Từ Thành Chuỗi Vector: `Token IDs` + `Padding` + `nn.Embedding`

Thay vì nén cả câu thành 1 hàng TF-IDF `(384,)` mất thứ tự, ta giữ nguyên **từng vị trí từ `t = 0, 1, ..., L - 1`**:

1. **Đánh số thứ tự từ (`Token IDs`):**
   - `<PAD> = 0` *(ô đệm cho câu ngắn)*, `<UNK> = 1` *(từ lạ chưa gặp lúc train)*, `"con" = 2`, `"hết" = 3`, `"sốt" = 4`, ...
   - Câu `"con sốt cao"` → `[2, 4, 9]`.
2. **Đệm cho bằng chiều dài (`Padding` — để đóng thành 1 batch tensor hình chữ nhật!):**
   - Trong Kotlin bạn có thể có `List<List<Int>>` độ dài khác nhau (`3` từ và `5` từ), nhưng GPU PyTorch đòi **ma trận hình chữ nhật đều tăm tắp `(B, L)`** (`Batch size × Seq length`).
   - Nếu `max_len = 5`: `[2, 4, 9]` → `[2, 4, 9, 0, 0]`.
3. **Bảng tra cứu vector ngữ nghĩa (`nn.Embedding(vocab_size, embed_dim)`):**
   - Tưởng tượng như một `Array<FloatArray>` (bảng tra cứu từ điển có `vocab_size` dòng, mỗi dòng là **vector đặc `embed_dim` chiều**, VD `32` hoặc `64` số thực — nhỏ gọn hơn hẳn vector thưa 384 chiều của TF-IDF!).
   - Khác với TF-IDF cứng nhắc, **các con số trong bảng `nn.Embedding` tự được cập nhật qua `loss.backward()`**! Sau khi train, `"sốt"` và `"cấp"` tự kéo nhau lại gần trong không gian vector!
   - **Biến đổi shape:**
     $$\text{token\_ids } (B, L) \xrightarrow{\text{nn.Embedding}} (B, L, E)$$
     *(Ví dụ: `36` tin nhắn × `20` vị trí từ × `32` chiều đặc trưng/từ!)*

---

## 3. Cơ Chế `GRU` (Gated Recurrent Unit) — "Toa Tàu Trí Nhớ Có 2 Cái Van"

Để đọc câu `[w_0, w_1, ..., w_{L-1}]` theo đúng thứ tự, mạng **GRU** chạy qua từng từ `t` như một **vòng `fold` / `runningFold` trong Kotlin** — mang theo một **bộ nhớ ngắn hạn `h_t` (*hidden state*)**:

```kotlin
// Trực giác Kotlin của 1 lớp GRU một chiều!
var h = zeroVector(hiddenDim)
for (wordVec in sentenceVectors) {
    h = gruCell(wordVec, h)   // Cập nhật trí nhớ dựa trên từ mới + trí nhớ cũ
}
```

Bên trong `gruCell` có **2 cái van thông minh** (dùng hàm Sigmoid mở từ `0.0` đến `1.0`, giúp khắc phục bệnh *"mau quên đầu câu"* của RNN cổ điển):
- **Van Xóa (`r_t` — Reset Gate):** Quyết định **quên bớt bao nhiêu quá khứ** khi gặp ngữ cảnh mới *(VD: chuyển sang vế câu sau dấu phẩy)*.
- **Van Cập Nhật (`z_t` — Update Gate):** Quyết định **giữ lại bao nhiêu trí nhớ cũ `h_{t-1}` vs nạp thêm thông tin từ mới `x_t`**:
  $$h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$
  - Gặp từ quan trọng (`"không"`, `"sốt"`, `"cấp cứu"`): $z_t \to 1$ → **mở van nạp thẳng vào trí nhớ!**
  - Gặp từ đệm vô thưởng vô phạt (`"thì"`, `"là"`, `"ơi"`): $z_t \to 0$ → **khóa van, bảo toàn trí nhớ cũ!**

*(So với `LSTM` có 3 van và 2 vector trạng thái, `GRU` chỉ có **2 van và 1 vector trạng thái `h_t`** → ít tham số hơn, train nhanh hơn, ít Overfitting hơn trên tập dữ liệu nhỏ — đó là lý do bài `GARN 2023` của thầy Hùng chọn `Bi-GRU`!)*

---

## 4. Tại Sao Phải Đọc **2 Chiều (`Bi-GRU` — Bidirectional GRU)**?

Xét từ **`"sốt"`** trong câu `"con sốt không hết cần cấp cứu"`:
- **Toa Xuôi (`→ Forward GRU`):** Đứng tại `"sốt"`, nó mới chỉ thấy `"con"` ở phía trước — **chưa hề biết phía sau là `"không hết"` (nguy hiểm!) hay `"đã hạ rồi"` (an toàn!)**.
- **Toa Ngược (`← Backward GRU`):** Chạy từ cuối câu ngược về đầu câu, nên khi đứng tại `"sốt"`, nó đã mang sẵn thông tin **`"cấp cứu ← cần ← hết ← không"`**!
- **Ghép đôi 2 chiều (*Concatenate*) tại mỗi vị trí từ `t`:**
  $$h_t = \big[\;\overrightarrow{h_t} \;\oplus\; \overleftarrow{h_t}\;\big] \in \mathbb{R}^{2H}$$
- **⚠️ Bẫy shape kinh điển trong PyTorch:**
  - Khi khai báo `nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)`:
    - `batch_first=True`: Bắt buộc nhớ bật để input/output giữ shape tự nhiên `(B, L, ...)` thay vì `(L, B, ...)`!
    - Output shape là **`(B, L, 2 * hidden_dim)`** (vì ghép cả chiều xuôi `H` + chiều ngược `H`!). Lớp tiếp theo phải nhận `2 * hidden_dim` nếu không sẽ báo lỗi lệch chiều!

---

# TIẾT 2 (Mở ở lượt sau): Đèn Pin `Self-Attention` ($\alpha_i$) — Giải Thích Hộp Đen XAI

Sau khi `Bi-GRU` xuất ra chuỗi vector ngữ cảnh $H = [h_0, h_1, \dots, h_{L-1}]$ có shape `(B, L, 2H)`, làm sao gộp cả `L` từ thành **1 vector đại diện duy nhất `(B, 2H)`** để đưa vào lớp phân loại `nn.Linear(2H, 4)`?
- *Cách ngây thơ:* Lấy trung bình đều tất cả các từ (*Mean Pooling*) → từ rác được coi ngang từ `"cấp cứu"`!
- *Cách thiên tài (**Additive Self-Attention** trong bài GARN):* Học một bộ chấm điểm $e_t = v^\top \tanh(W_a h_t + b_a)$, che mặt nạ các ô `<PAD>` bằng $-\infty$, qua **Softmax** ra **trọng số chú ý $\alpha_t$** ($\sum_t \alpha_t = 1$), rồi lấy tổng có trọng số:
  $$c = \sum_{t=0}^{L-1} \alpha_t h_t$$
- **Phần thưởng XAI tuyệt đẹp:** In bảng $\alpha_t$ ra màn hình, bạn thấy ngay AI đang **rọi đèn pin bao nhiêu %** vào từng chữ (`"cấp": 34%`, `"cứu": 31%`, `"sốt": 22%`, `"con": 5%`...)!
