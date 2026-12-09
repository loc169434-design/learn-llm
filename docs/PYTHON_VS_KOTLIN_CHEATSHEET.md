# Bộ Cú Pháp Đối Chiếu Thực Chiến: Kotlin (Android) ↔ Python & NumPy (AI)

> **Mục đích:** Sổ tay tra cứu nhanh dành riêng cho Mobile Dev Kotlin chuyển sang Python AI/Backend — mỗi khi đang nghĩ bằng tư duy Kotlin mà quên cú pháp Python hoặc NumPy, chỉ cần tra thẳng bảng này!

---

## 1. Biến, Kiểu Dữ Liệu, Null-Safety & Chuỗi

| Mục đích | Kotlin (Android) | Python (3.10+) | Ghi chú |
| :--- | :--- | :--- | :--- |
| Khai báo biến | `val x: Int = 10` / `var y = 1.5` | `x: int = 10` / `y = 1.5` | Python không có `val`/`var`; type hint `: int` chỉ để IDE kiểm tra |
| Giá trị rỗng (Null) | `var name: String? = null` | `name: str \| None = None` | Python dùng `None` (viết hoa chữ N) |
| Kiểm tra null | `if (name != null)` | `if name is not None:` | Luôn dùng `is None` / `is not None` (không dùng `== None`) |
| Toán tử Elvis `?:` | `val s = text ?: ""` | `s = text or ""` *(hoặc `"" if text is None else text`)* | Cẩn thận: `0 or 5` ra `5` vì `0` là falsy trong Python! |
| Logic `AND / OR / NOT` | `a && b`, `a \|\| b`, `!a` | `a and b`, `a or b`, `not a` | **Đừng dùng `&` thay cho `and`** (trong Python `&` là phép bit!) |
| Nội suy chuỗi | `"Xin chào $name, tuổi ${age + 1}"` | `f"Xin chào {name}, tuổi {age + 1}"` | Gọi là **f-string**, format số thập phân: `f"{score:.3f}"`, `f"{acc:.1%}"` |
| Chuỗi Regex (Raw) | `"""[^\w\s]"""` | `r"[^\w\s]"` | Thêm `r` trước ngoặc kép để `\w`, `\s` không bị báo `SyntaxWarning` |
| Toán tử 3 ngôi | `val k = if (a > 0) "Dương" else "Âm"` | `k = "Dương" if a > 0 else "Âm"` | Thứ tự đảo ngược so với Kotlin! |

---

## 2. Vòng Lặp & Phạm Vi (`for`, `range`, `enumerate`, `zip`)

> **⚠️ Bẫy hay gặp nhất của dev Kotlin:** `for row in rows` (khi `rows = 36`) sẽ báo lỗi `TypeError: 'int' object is not iterable` — bắt buộc bọc `range(rows)`!

| Mục đích | Kotlin | Python |
| :--- | :--- | :--- |
| Lặp từ `0` đến `n - 1` | `for (i in 0 until n) { ... }` | `for i in range(n):` |
| Lặp từ `a` đến `b` (gồm cả `b`) | `for (i in a..b) { ... }` | `for i in range(a, b + 1):` |
| Lặp đủ `n` lần, không dùng biến đếm | `repeat(200) { ... }` | `for _ in range(200):` |
| Lặp qua phần tử của List | `for (word in words) { ... }` | `for word in words:` |
| Lặp lấy cả `index` lẫn `value` | `words.forEachIndexed { idx, w -> ... }` | `for idx, w in enumerate(words):` |
| Lặp song song 2 danh sách | `texts.zip(labels).forEach { (t, l) -> ... }` | `for t, l in zip(texts, labels):` |
| Lặp qua Key & Value của Map | `for ((k, v) in map) { ... }` | `for k, v in d.items():` |

---

## 3. Collections, Slicing & List/Dict Comprehension

| Mục đích | Kotlin | Python |
| :--- | :--- | :--- |
| List / MutableList | `mutableListOf(1, 2, 3)` | `nums = [1, 2, 3]` |
| Thêm 1 phần tử / Thêm cả list | `list.add(x)` / `list.addAll(other)` | `nums.append(x)` / `nums.extend(other)` |
| Độ dài / Kiểm tra rỗng | `list.size` / `list.isEmpty()` | `len(nums)` / `not nums` |
| Set (tập không trùng) | `setOf("anh", "em")` | `{"anh", "em"}` *(Set rỗng phải viết `set()`, vì `{}` là Dict!)* |
| Map / Dict | `mapOf("bv" to "bệnh viện")` | `{"bv": "bệnh viện"}` |
| Lấy giá trị kèm default | `map.getOrDefault(k, 0)` | `d.get(k, 0)` |
| Tuple (cặp/bộ bất biến) | `Pair(a, b)` / `Triple(a, b, c)` | `(a, b)` hoặc `(a, b, c)` |
| Destructuring (tách biến) | `val (rows, cols) = pair` | `rows, cols = logits.shape` |
| **Map** (biến đổi từng phần tử) | `nums.map { it * 2 }` | `[x * 2 for x in nums]` |
| **Filter** (lọc phần tử) | `words.filter { it !in stop }` | `[w for w in words if w not in stop]` |
| **Map + Filter gộp chung** | `nums.filter { it > 0 }.map { it * 2 }` | `[x * 2 for x in nums if x > 0]` |
| **Any / All** | `kws.any { it in text }` / `all { ... }` | `any(k in text for k in kws)` / `all(...)` |
| **Sort giảm dần theo field** | `items.sortedByDescending { it.score }` | `sorted(items, key=lambda x: x["score"], reverse=True)` |
| Lấy max theo field | `results.maxBy { it.macroF1 }` | `max(results, key=lambda item: item["macro_f1"])` |
| **Slicing (cắt đoạn)** | `list.subList(0, 3)` / `list.last()` | `nums[0:3]` / `nums[-1]` *(phần tử cuối)* |
| Đảo ngược danh sách | `list.reversed()` | `nums[::-1]` |

---

## 4. Hàm, Lambda, Class, Data Class & Async

| Mục đích | Kotlin | Python |
| :--- | :--- | :--- |
| Định nghĩa hàm | `fun add(a: Int, b: Int = 1): Int = a + b` | `def add(a: int, b: int = 1) -> int: return a + b` |
| Lambda ngắn | `{ x: Int -> x * 2 }` | `lambda x: x * 2` |
| Data Class (immutable) | `data class User(val name: String, val age: Int)` | `@dataclass(frozen=True)` hoặc `class User(BaseModel):` (Pydantic) |
| Class thường + Constructor | `class Service(private val key: String)` | `class Service:` + `def __init__(self, key: str): self._key = key` |
| Interface (cho DI / Mock) | `interface DriveAiService { fun triage(...): T }` | `class DriveAiService(Protocol): def triage(self, ...) -> T: ...` |
| Bắt & ném ngoại lệ | `try { ... } catch (e: Exception) { throw ... }` | `try: ... except ValueError as e: raise ...` |
| Coroutine & Flow | `suspend fun ...` + `Flow<String> { emit(x) }` | `async def ...` + `AsyncIterator[str]` + `yield x` |
| Điểm chạy file (`main`) | `fun main() { ... }` | `if __name__ == "__main__":` |

---

## 5. NumPy Cho AI & Machine Learning (Trọng Tâm Bài 01 → Bài 04)

Trong Kotlin bạn thường dùng `Array<DoubleArray>` + 2 vòng `for` lồng nhau; trong NumPy bạn **thao tác thẳng trên cả ma trận cùng lúc** (vừa ngắn 5 lần, vừa nhanh hơn 50–100 lần vì chạy lõi C bên dưới).

### A. Khởi tạo & Kiểm tra kích thước
| Mục đích | Cú pháp NumPy | Hình dung tương đương Kotlin |
| :--- | :--- | :--- |
| Xem kích thước `(dòng, cột)` | `n, c = logits.shape` | `val n = mat.size; val c = mat[0].size` |
| Ma trận toàn số `0` cỡ `F × C` | `W = np.zeros((F, C), dtype=np.float64)` | `Array(F) { DoubleArray(C) { 0.0 } }` |
| Vector toàn số `0` cỡ `C` | `b = np.zeros(C, dtype=np.float64)` | `DoubleArray(C) { 0.0 }` |
| Dãy chỉ số `0, 1, ..., N-1` | `np.arange(N)` | `(0 until N).toList().toIntArray()` |

### B. Truy cập & Cắt Ma Trận 2D (Cực dễ nhầm dấu `:`!)
Giả sử `M` có shape `(N, C)` (hàng `0..N-1`, cột `0..C-1`):

| Biểu thức NumPy | Ý nghĩa thật | Tương đương Kotlin |
| :--- | :--- | :--- |
| `M[row, col]` | Lấy **1 ô** tại hàng `row`, cột `col` | `M[row][col]` |
| `M[row, :]` | Lấy **nguyên hàng `row`** (tất cả cột) | `M[row]` |
| `M[:, col]` | Lấy **nguyên cột `col`** (tất cả hàng) | `M.map { it[col] }` |
| `M[row:, :]` | ⚠️ Lấy **từ hàng `row` trở xuống tới hết bảng!** | `M.slice(row until M.size)` *(Hay gõ nhầm dấu `:` ở đây!)* |
| **`M[np.arange(N), y_idx]`** | **Fancy Indexing:** Hàng `0` lấy cột `y_idx[0]`, hàng `1` lấy cột `y_idx[1]`, ..., trả về mảng `(N,)` | `(0 until N).map { i -> M[i][yIdx[i]] }` |
| **`M[np.arange(N), y_idx] = 1.0`** | **Gán One-Hot siêu gọn:** Đặt `1.0` vào đúng cột `y_idx[i]` của từng hàng `i` | `for (i in 0 until N) { M[i][yIdx[i]] = 1.0 }` |

### C. Quy tắc `axis` và `keepdims=True` (Bí kíp Broadcasting!)
Hãy nhớ khẩu quyết:
- **`axis=0` (Chiều dọc ↓):** Gộp **từ trên xuống dưới** theo từng cột → kết quả còn **theo từng cột** (VD: ma trận `(36, 4)` lấy `np.sum(diff, axis=0)` ra vector `(4,)` — mỗi lớp 1 tổng cho `grad_b`!).
- **`axis=1` (Chiều ngang →):** Gộp **từ trái sang phải** theo từng hàng → kết quả còn **theo từng hàng** (VD: ma trận `(36, 4)` lấy `np.max(logits, axis=1, keepdims=True)` ra cột `(36, 1)` — mỗi tin nhắn 1 giá trị lớn nhất!).
- **`keepdims=True`:** Giữ nguyên chiều `(36, 1)` thay vì bị bẹp thành `(36,)`. Khi đó:
  - `(36, 4) - (36, 1)` → NumPy **tự nhân bản cột `(36, 1)` sang 4 cột** rồi trừ từng hàng (gọi là **Broadcasting**)!
  - `(36, 4) - (36,)` → **LỖI `ValueError: operands could not be broadcast together`**!

### D. Các phép toán Toán học AI hay dùng nhất
| Phép toán | Cú pháp NumPy | Ý nghĩa trong AI (`lab01` – `lab03`) |
| :--- | :--- | :--- |
| Nhân ma trận (Matrix Multiply) | `X @ W` | `(N, F) @ (F, C)` → `(N, C)` *(Khác `X * W` là nhân từng ô!)* |
| Chuyển vị (Transpose) | `X.T` | Đổi `(N, F)` thành `(F, N)` để nhân `X.T @ diff` ra `(F, C)` |
| Hàm mũ $e^x$ / Log tự nhiên $\ln(x)$ | `np.exp(a)` / `np.log(a)` | Dùng trong `Softmax` và `Cross-Entropy Loss` |
| Kẹp giá trị trong `[min, max]` | `np.clip(p, 1e-12, 1.0)` | Chặn `p = 0.0` trước khi tính `np.log(p)` (tránh `-inf`) |
| Trung bình / Tổng | `np.mean(a)` / `np.sum(a)` | Tính trung bình Loss trên toàn bộ `N` mẫu |
| Chỉ số phần tử lớn nhất | `np.argmax(probs, axis=1)` | Chọn nhãn có xác suất cao nhất cho từng tin nhắn (`0..3`) |
| Chỉ số sắp xếp tăng/giảm dần | `np.argsort(scores)[::-1]` | Lấy Top-K câu lịch sử giống nhất trong Twin Search / RAG |
| Lưu / Đọc ma trận nhị phân | `np.save(path, M)` / `np.load(path)` | Lưu Vector Store `.npy` ở Bài 22 (nhanh gấp trăm lần JSON) |

---

## 6. Pandas & FastAPI Hay Dùng Trong Dự Án

| Mục đích | Kotlin | Python (Pandas / FastAPI) |
| :--- | :--- | :--- |
| Lọc bảng theo 2 điều kiện | `rows.filter { it.city == "HCM" && it.age > 20 }` | `df[(df["city"] == "HCM") & (df["age"] > 20)]` *(Riêng Pandas mới dùng `&` + ngoặc tròn!)* |
| Xử lý ô `null` | `rows.map { it.amount ?: 0.0 }` | `df["amount"].fillna(0)` |
| Gom nhóm + tổng hợp | `rows.groupBy { it.city }.mapValues { ... }` | `df.groupby("city")["amount"].agg(["count", "sum", "mean"])` |
| Join 2 bảng | `txs.mapNotNull { ... }` | `pd.merge(df_tx, df_users, on="user_id", how="inner")` |
| Dependency Injection + Mock | Hilt / Fake Repo trong Test | `Depends(_provide_service)` + `app.dependency_overrides[...]` |

---

## 7. PyTorch Deep Learning (Từ Ngày 04 Trở Đi)

| Mục đích | NumPy (Ngày 03) / Kotlin | PyTorch (Ngày 04+) | Ghi chú quan trọng |
| :--- | :--- | :--- | :--- |
| Tạo Tensor đặc trưng / nhãn | `np.array(X, dtype=np.float32)` | `torch.tensor(X, dtype=torch.float32)` / `torch.long` | Nhãn cho `CrossEntropyLoss` bắt buộc kiểu `torch.long` (`int64`) |
| Chọn GPU Apple Silicon (`mps`) | Chỉ chạy CPU | `device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")` | Đưa cả `model.to(device)` và `X.to(device)` lên cùng thiết bị! |
| Định nghĩa mạng Nơ-ron | Tự khai báo `W, b` rời rạc | `class MessageMLP(nn.Module):` + `def forward(self, x):` | Nhớ gọi `super().__init__()` trong `__init__`! |
| Lớp tuyến tính / Phi tuyến / Chống học vẹt | `X @ W + b` / `np.maximum(0, x)` | `nn.Linear(in_f, out_f)` / `nn.ReLU()` / `nn.GELU()` / `nn.Dropout(0.3)` | Không cần tự tạo `W, b` nữa! |
| Hàm mất mát phân loại nhiều lớp | Tự viết `softmax` + `cross_entropy` | `criterion = nn.CrossEntropyLoss()` | **KHÔNG** gọi `softmax` trước khi đưa vào `criterion`! |
| Thuật toán tối ưu (tự chỉnh `lr`) | Tự viết `W = W - lr * grad_W` | `optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)` | Hội tụ nhanh và êm hơn SGD tay rất nhiều |
| Vòng lặp 5 dòng bất hủ (1 Epoch) | Tự đạo hàm tay `grad_W = X.T @ diff` | `zero_grad() → logits=model(X) → loss=criterion(...) → loss.backward() → optimizer.step()` | Thiếu `zero_grad()` = đạo hàm cộng dồn nổ tung! |
| Chế độ Train vs Chấm điểm Test | Không phân biệt | `model.train()` khi học; `model.eval()` + `with torch.no_grad():` khi test | Tắt Dropout & tắt lưu đồ thị đạo hàm để kết quả ổn định, nhanh hơn |
| Lấy số Python / mảng NumPy từ Tensor | Đã là số thường | `loss.item()` / `preds.cpu().numpy()` | Muốn chuyển sang sklearn (`f1_score`), nhớ đưa về `.cpu().numpy()`! |
| **Bảng tra cứu Embedding (Ngày 05)** | `Map<Int, FloatArray>` (`JOIN` hồ sơ từ) | `nn.Embedding(vocab_size, embed_dim, padding_idx=0)` | Đổi `(B, L)` IDs → `(B, L, E)` 3 chiều; vector tự học qua `backward()`! |
| **Mạng chuỗi 2 chiều `Bi-GRU`** | `runningFold` xuôi + ngược rồi `a + b` | `nn.GRU(E, H, batch_first=True, bidirectional=True)` | Trả về `(gru_out, h_n)`; `gru_out` có shape **`(B, L, 2*H)`**! |
| **Thêm / Bỏ 1 chiều cỡ `1`** | Bọc `listOf(x)` / mở `list.single()` | `t.unsqueeze(-1)` / `t.squeeze(-1)` | VD `(B, L)` → `(B, L, 1)` để nhân từng từ với `(B, L, 2H)`! |
| **Mặt nạ che `<PAD>` (Attention)** | `if (!isReal) -1e9 else score` | `scores.masked_fill(~pad_mask, -1e9)` | `~` là đảo boolean (`!`) của PyTorch Tensor; phải che **`-1e9`** (không phải `0`!) |
| **HuggingFace Tokenizer (Ngày 06)** | Tự cắt từ + đệm 0 bằng tay | `tokenizer(texts, padding=True, truncation=True, return_tensors="pt")` | Trả về `input_ids (B, L)` và `attention_mask (B, L)` (`1`=thật, `0`=PAD) |
| **Nạp Pretrained Backbone** | `ModelFactory.load(name)` | `AutoModel.from_pretrained(model_name)` | `outputs.last_hidden_state` có shape `(B, L, D)` (VD `D = 384`) |
| **Đóng băng trọng số (Freeze)** | Đặt biến thành `val` (read-only) | `for p in encoder.parameters(): p.requires_grad = False` | Tắt cập nhật Autograd cho Backbone để chống Overfitting trên ít dữ liệu |
| **Kẹp cận dưới chống chia 0** | `count.coerceAtLeast(1e-9)` | `tensor.clamp(min=1e-9)` | Dùng ở mẫu số của `Masked Mean Pooling` |

---

## 8. 8 "Cái Bẫy Kinh Điển" Khi Dev Kotlin Chuyển Sang Python & PyTorch

1. **Quên `range()` khi lặp theo số nguyên:** Viết `for i in n:` thay vì `for i in range(n):`.
2. **Dùng `&` / `|` thay cho `and` / `or` ở câu lệnh `if`:** Trong `if a and b:` luôn dùng chữ `and`/`or`; chỉ dùng `&`/`|` khi lọc mảng NumPy/Pandas.
3. **Dùng `is []` để kiểm tra list rỗng:** Trong Python `is` so sánh **địa chỉ ô nhớ** (giống `===` bên Kotlin) nên `my_list is []` luôn `False` — luôn viết `if not my_list:`!
4. **Nhầm `logits[row:, :]` với `logits[row, :]`:** Dư 1 dấu `:` biến "1 hàng thứ `row`" thành "tất cả các hàng từ `row` trở xuống".
5. **Quên `keepdims=True` khi trừ/chia theo hàng trong NumPy:** Làm shape `(N, 1)` bị bẹp thành `(N,)` gây lỗi Broadcasting.
6. **Nhầm `@` với `*` trên ma trận:** `A @ B` là nhân ma trận đại số tuyến tính; `A * B` là nhân từng phần tử cùng vị trí (*element-wise*).
7. **Gán `list`/`dict` mặc định trong tham số hàm:** Đừng viết `def f(items=[]):` (mảng bị dùng chung giữa các lần gọi!) — hãy viết `def f(items: list | None = None):`.
8. **Quên `optimizer.zero_grad()` hoặc `model.eval()` trong PyTorch:** Quên `zero_grad()` làm đạo hàm cộng dồn sai hướng; quên `model.eval()` làm Dropout vẫn bật ngẫu nhiên lúc test!
