# Lý Thuyết Ngày 04: Bước Nhảy Sang Deep Learning — Mạng Nơ-ron `MLP`, Hàm Phi Tuyến `ReLU`/`GELU` & Phép Màu `PyTorch Autograd`

> **Mục tiêu hiểu bản chất:** Ở Ngày 03, bạn đã tự tay viết vòng lặp `Forward -> Backward -> Update` bằng NumPy thuần — nhưng mô hình đó mới chỉ có **1 lớp tuyến tính duy nhất** (`X @ W + b`) và bạn phải tự ngồi tính công thức đạo hàm bằng tay! Ở Ngày 04, ta giải đáp **tại sao 1 lớp tuyến tính sẽ "đụng trần"**, làm sao **Hidden Layer + `ReLU`/`GELU`** bẻ cong được mặt phẳng quyết định, và cách **PyTorch (`loss.backward()`)** tự động tính đạo hàm cho mạng hàng triệu tham số chỉ trong 1 dòng code!

---

# TIẾT 1: Bức Tường Của Mô Hình Tuyến Tính (`XOR`), Mạng `MLP` & Cầu Chì Phi Tuyến (`ReLU` / `GELU`)

## 1. Tại sao mô hình tuyến tính Ngày 02–03 bị "đụng trần"? (Bài toán `XOR` trên ô tô)

Ở Ngày 02 (Logistic Regression, Linear SVM) và Ngày 03 (NumPy Softmax), mô hình chỉ tính đúng 1 biểu thức tuyến tính:
$$z = w_1 x_1 + w_2 x_2 + b$$
Về mặt hình học, biểu thức này **chỉ kẻ được ĐÚNG 1 đường thẳng duy nhất** để chia đôi không gian!

Hãy thử xét bài toán cảnh báo an toàn cực thực tế cho **DriveSafeAI** (chính là bài toán kinh điển **`XOR`** trong lịch sử AI):
- $x_1$: **Xi-nhan** (`0` = Tắt, `1` = Bật)
- $x_2$: **Vô lăng rẽ** (`0` = Đi thẳng, `1` = Đang rẽ)

| $x_1$ (Xi-nhan) | $x_2$ (Đang rẽ) | Tình huống thực tế | Nhãn cần dự đoán |
| :---: | :---: | :--- | :---: |
| `0` | `0` | Đi thẳng, không bật xi-nhan | **An toàn (`0`)** |
| `1` | `1` | Bật xi-nhan đúng luật rồi mới rẽ | **An toàn (`0`)** |
| `0` | `1` | Rẽ đột ngột mà **quên bật xi-nhan**! | **Cảnh báo (`1`)** |
| `1` | `0` | Đi thẳng cả cây số mà **quên tắt xi-nhan**! | **Cảnh báo (`1`)** |

👉 Nếu chấm 4 điểm này lên giấy: 2 điểm **An toàn** nằm ở góc chéo `(0, 0)` và `(1, 1)`; 2 điểm **Cảnh báo** nằm ở 2 góc chéo còn lại `(0, 1)` và `(1, 0)`.
- **Bạn có thể vẽ ĐÚNG 1 đường thẳng duy nhất để tách 2 điểm Cảnh báo ra khỏi 2 điểm An toàn không?**
- **KHÔNG BAO GIỜ!** (Toán học chứng minh là bất khả thi — mô hình tuyến tính đụng trần ở `50%`–`75%`!).
- Trong xử lý tin nhắn tiếng Việt cũng y hệt: *"gấp"* là `URGENT`, nhưng *"không gấp đâu anh"* (có cả `"không"` + `"gấp"`) lại đổi chiều thành `NORMAL` — ngữ nghĩa phụ thuộc vào **sự tương tác phi tuyến giữa nhiều từ** chứ không chỉ cộng dồn điểm từng từ rời rạc!

---

## 2. Giải pháp: Mạng Nơ-ron Nhiều Lớp (`MLP` — Multi-Layer Perceptron)

Thay vì đi thẳng `Input -> Output`, ta chen thêm **Tầng Ẩn (*Hidden Layer*)** gồm nhiều nơ-ron trung gian ở giữa:

$$\text{Input } (X) \xrightarrow{W_1, b_1} \text{Hidden Layer } (h) \xrightarrow{\text{Activation}} a \xrightarrow{W_2, b_2} \text{Output } (\hat{y})$$

Trực giác cực kỳ đời thường:
- **Nơ-ron ẩn 1** tự học đường thẳng kiểm tra: *"Có ít nhất 1 trong 2 cái (xi-nhan HOẶC rẽ) đang bật không?"*
- **Nơ-ron ẩn 2** tự học đường thẳng kiểm tra: *"Có phải cả 2 cái đang bật CÙNG LÚC không?"*
- **Tầng Output** chỉ cần ghép kết quả của 2 nơ-ron ẩn lại (*"Bật ít nhất 1 cái, NHƯNG KHÔNG phải cả 2 cùng bật"*) → tạo ra một **dải băng tách ngọt 100% bài toán XOR!**

---

## 3. Câu hỏi phỏng vấn kinh điển: Tại sao BẮT BUỘC phải có Hàm Kích Hoạt Phi Tuyến (`ReLU` / `GELU`)?

> **Câu hỏi Senior AI cực hay bị hỏi:** *"Nếu tôi xếp chồng 100 tầng `nn.Linear` liên tiếp mà QUÊN đặt `ReLU` ở giữa, mạng có thông minh hơn mạng 1 tầng không?"*

**Câu trả lời: KHÔNG — NÓ SỤP ĐỔ THÀNH ĐÚNG 1 TẦNG DUY NHẤT!**
Chứng minh bằng đúng 1 dòng đại số:
$$y = (X \cdot W_1) \cdot W_2 = X \cdot \underbrace{(W_1 \cdot W_2)}_{W_{\text{gộp}}} = X \cdot W_{\text{gộp}}$$
Nhân bao nhiêu ma trận tuyến tính liên tiếp đi nữa thì kết quả vẫn chỉ là **1 phép nhân ma trận duy nhất** → vẫn chỉ kẻ được đúng 1 đường thẳng và vẫn bó tay trước bài toán `XOR`!

Để phá vỡ sự "sụp đổ tuyến tính" đó, ta gắn một **cầu chì phi tuyến (*Activation Function*)** sau mỗi tầng ẩn:

1. **`ReLU(x) = max(0, x)`** (*Rectified Linear Unit* — Vua của Deep Learning cổ điển & CNN):
   - Nếu $x \le 0$ → bẻ gãy phẳng về **`0`** (tắt nơ-ron).
   - Nếu $x > 0$ → giữ nguyên **`x`** (cho tín hiệu đi thẳng).
   - **Tại sao `ReLU` vượt mặt `Sigmoid`?** Nhanh cực kỳ (chỉ 1 phép so sánh `> 0`), đạo hàm ở vùng dương luôn bằng `1` nên không bị triệt tiêu đạo hàm (*Vanishing Gradient*) khi mạng sâu!
   - **Nhược điểm nhỏ (*Dying ReLU*):** Nếu 1 nơ-ron bị đẩy sâu vào vùng âm, đạo hàm của nó bằng `0` mãi mãi nên "chết luôn" không học lại được.

2. **`GELU(x)`** (*Gaussian Error Linear Unit* — Chuẩn của BERT, PhoBERT, GPT, Gemini):
   - Gần giống `ReLU` nhưng **uốn cong mượt mà quanh điểm `0`** (không gãy góc nhọn và vẫn giữ một chút độ dốc ở vùng âm nhỏ để cứu nơ-ron khỏi chết hẳn).
   - Vì vậy hầu hết mọi mô hình Transformer hiện đại đều chọn **`GELU`** (hoặc `SiLU/SwiGLU`).

---

# TIẾT 2: PyTorch `Tensor`, GPU Apple Silicon (`mps`) & Phép Màu `Autograd` (`loss.backward()`)

## 4. PyTorch `Tensor` là gì? (Đối chiếu thẳng với `NumPy ndarray`)

Hãy coi **`torch.Tensor`** chính là **`np.ndarray` được gắn thêm 2 siêu năng lực**:
1. **Chạy trên GPU** (trên máy Mac Apple Silicon là **`mps`** — Metal Performance Shaders; trên máy NVIDIA là **`cuda`**) nhanh gấp 10–100 lần CPU.
2. **Tự ghi nhớ lịch sử phép tính (`Computational Graph`)** để tự động tính ngược mọi đạo hàm (**`Autograd`**)!

| Khái niệm Ngày 03 (NumPy thuần) | Tương đương Ngày 04 (PyTorch) | Ghi chú thực chiến |
| :--- | :--- | :--- |
| `np.array(X, dtype=np.float32)` | `torch.tensor(X, dtype=torch.float32)` | PyTorch mặc định dùng `float32` cho GPU |
| Tự khai báo `W`, `b` + viết `X @ W + b` | `nn.Linear(in_features, out_features)` | Tự khởi tạo trọng số thông minh (Kaiming/Xavier) |
| Tự viết `softmax` + `compute_cross_entropy_loss` | `nn.CrossEntropyLoss()` | **Cảnh báo:** Đã tích hợp sẵn `LogSoftmax` bên trong → **KHÔNG** gọi `softmax` trước khi đưa vào `CrossEntropyLoss`! |
| Tự tính tay `diff`, `grad_W`, `grad_b` | **`loss.backward()`** | Tự áp dụng **Chain Rule** (Quy tắc dây chuyền) tính đạo hàm cho mọi lớp trong 1 dòng! |
| Tự viết `W = W - lr * grad_W` | **`optimizer.step()`** (VD `Adam`) | `Adam` tự điều chỉnh tốc độ học riêng cho từng trọng số (hội tụ nhanh & êm hơn SGD thường rất nhiều!) |

---

## 5. Vòng Lặp Huấn Luyện 5 Dòng Bất Hủ Của Mọi Mô Hình PyTorch

Từ mạng MLP nhỏ hôm nay đến Bi-GRU Ngày 05, PhoBERT Ngày 06, hay Vision MobileNetV3 Ngày 09 — **TẤT CẢ đều chạy đúng 5 dòng vàng này mỗi Epoch**:

```python
optimizer.zero_grad()          # 1. Xóa sạch đạo hàm cũ của vòng trước (QUÊN dòng này = đạo hàm bị cộng dồn nổ tung!)
logits = model(X_train_t)      # 2. Forward Pass: đưa dữ liệu đi xuôi qua mạng (trả về logits thô, CHƯA softmax)
loss = criterion(logits, y_t)  # 3. Tính nỗi đau Cross-Entropy Loss
loss.backward()                # 4. Backward Pass (Autograd): lan truyền ngược tính grad cho mọi W, b!
optimizer.step()               # 5. Update Step: Adam tự cập nhật toàn bộ trọng số theo grad vừa tính
```

### 2 bẫy sống còn của người mới học PyTorch (hay hỏi phỏng vấn!)
1. **Quên `optimizer.zero_grad()`:** Mặc định PyTorch **cộng dồn** gradient qua các vòng (`grad += new_grad`). Nếu quên xóa về `0` ở đầu mỗi bước, bước đi sẽ bị lệch hướng bởi lịch sử cũ!
2. **Quên `model.eval()` và `with torch.no_grad():` khi chấm điểm tập Test / Inference:**
   - Khi train ta thường bật **`nn.Dropout(p=0.3)`** (ngẫu nhiên tắt 30% nơ-ron mỗi bước để ép mạng không được học vẹt một vài từ tủ → chống Overfitting!).
   - Khi chấm điểm Test (`model.eval()`), ta phải **tắt Dropout** để dùng 100% sức mạnh mạng và bật `with torch.no_grad():` để **không lưu đồ thị đạo hàm** (tiết kiệm RAM và chạy nhanh gấp đôi!).
