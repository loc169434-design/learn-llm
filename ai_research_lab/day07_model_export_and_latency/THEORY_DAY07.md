# Lý Thuyết Ngày 07: Đưa AI Ra Đời Thật — Lượng Tử Hóa (`Quantization`), Xuất Model (`ONNX` / `TorchScript`) & Đo Độ Trễ (`Latency ms`)

> **Mục tiêu hiểu bản chất (Đúng sở trường Mobile + AI Engineer!):** Train được model trên laptop chỉ mới đi được **50% chặng đường**. Một file Transformer `FP32` nặng **`471 MB`** (như `MiniLM` ở Ngày 06) mà nhét thẳng vào file `.apk` Android thì người dùng sẽ xóa app ngay vì quá nặng và hao pin! Ở Ngày 07, ta học **3 kỹ thuật nén & triển khai chuẩn Production**: (1) **Ép cân 4 lần** bằng `Quantization (FP32 → INT8)`, (2) **Xuất model độc lập không cần Python** bằng `ONNX` / `TorchScript`, và (3) **Đo độ trễ chuẩn kỹ sư (`Warm-up`, `P50`, `P95`)** để thiết kế kiến trúc **Hybrid Edge + Cloud** cho `DriveSafeAI`!

---

# TIẾT 1: Lượng Tử Hóa (`Quantization`), Chuẩn `ONNX` Cho Android & Bài Toán Độ Trễ Trên Ô Tô

## 1. Tại sao không thể mang nguyên file PyTorch `.pt` nhét vào App Android?

Khi bạn train ở Ngày 04–06, mỗi con số trọng số `W` được lưu ở dạng **số thực 32-bit (`FP32` = `4 bytes`)**:
- `MiniLM` có `117.6 triệu` tham số $\times 4\text{ bytes} \approx \mathbf{471\text{ MB}}$!
- Ngoài ra, App Android chạy bằng **Kotlin / C++ (JVM / NDK)**, không cài sẵn cả bộ `Python + PyTorch 2GB` trên điện thoại khách hàng được!

👉 Để AI chạy **ngon — bổ — nhẹ — offline** trên điện thoại hoặc server Production, ta cần **2 phép biến hình**: **Nén số (`Quantization`)** và **Đóng gói đa nền tảng (`ONNX` / `TorchScript`)**!

---

## 2. Lượng Tử Hóa (`Quantization`) bằng ngôn ngữ đời thường: Ép cân **4 lần** mà gần như không mất độ chính xác!

Hãy hình dung trọng số `W` đang được ghi với độ chi tiết thừa thãi như cân tiểu ly phòng thí nghiệm:
- **`FP32` (32-bit float — `4 bytes` / số):** `0.38472915`, `-0.71928401` *(tốn 4 byte cho 1 con số!)*.
- **`FP16` (16-bit float — `2 bytes` / số):** `0.3848`, `-0.7192` → **Giảm 2× dung lượng** (chạy cực nhanh trên GPU hiện đại).
- **`INT8` (8-bit integer — `1 byte` / số):** Chỉ dùng đúng **256 bậc nguyên từ `-128` đến `+127`** → **Giảm 4× dung lượng (`471 MB → ~118 MB`) và chạy CPU nhanh hơn 2–4×!**

### Công thức nén `FP32 → INT8` (Symmetric Quantization — Siêu đơn giản!)
Giả sử các số thực trong một ma trận $W$ nằm từ $-0.80$ đến $+0.80$ ($\max|W| = 0.80$):
1. **Tính Hệ số quy đổi (*Scale* $s$):**
   $$s = \frac{\max(|W|)}{127} = \frac{0.80}{127} \approx 0.0063$$
2. **Nén sang số nguyên 8-bit (*Quantize*):**
   $$q = \text{round}\!\left(\frac{W}{s}\right) \in [-128, 127]$$
   *(Ví dụ: $W = 0.3847 \rightarrow q = \text{round}(0.3847 / 0.0063) = \mathbf{61}$ — lưu chỉ tốn **1 byte**!)*
3. **Giải nén khi cần kiểm tra (*Dequantize*):**
   $$\hat{W} = q \times s = 61 \times 0.0063 = \mathbf{0.3843}$$
   👉 **Sai số làm tròn chỉ có `0.0004`!** Độ chính xác phân loại gần như giữ nguyên **99%**, nhưng file nhẹ đi **4 lần** và nhân số nguyên `INT8` trên chip điện thoại nhanh gấp bội nhân số thực `FP32`!

*(Trong PyTorch có sẵn **Dynamic Quantization** — chỉ cần gọi 1 hàm là tự động nén toàn bộ các lớp `nn.Linear` sang `INT8` mà không cần train lại!)*

---

## 3. `ONNX` (Open Neural Network Exchange) & `TorchScript` — "File `.apk` / PDF chung cho mọi mô hình AI"

| Chuẩn đóng gói | Bản chất dễ hiểu (So với Android) | Khi nào dùng? |
| :--- | :--- | :--- |
| **`PyTorch state_dict (.pt)`** | Chỉ lưu bảng số `W, b` (phải có sẵn file code Python định nghĩa class `MessageMLP` mới nạp được!) | Lưu checkpoint lúc đang nghiên cứu/train |
| **`TorchScript (.pt)`** | Đóng gói **cả kiến trúc mạng + trọng số** thành 1 file chạy được bằng C++ (`LibTorch`) | Server C++ hoặc PyTorch Mobile |
| **`ONNX (.onnx)`** *(Chuẩn công nghiệp #1!)* | Định dạng mở trung lập (như **PDF / JSON** của thế giới AI): Train bằng PyTorch/TensorFlow → Xuất `.onnx` → Chạy trên **Android (`ONNX Runtime Mobile` — Kotlin)**, iOS (`CoreML`), Web (`WebGPU`), Server C++/Rust/Java mà **KHÔNG CẦN PYTHON!** | Triển khai thực tế đa nền tảng (đặc biệt **App Android `DriveSafeAI`**!) |

---

## 4. Đo Độ Trễ Chuẩn Kỹ Sư (`Warm-up`, `P50`, `P95`) & Kiến Trúc Lai (`Hybrid Edge + Cloud`)

### 3 quy tắc vàng khi benchmark tốc độ AI (hay bị hỏi khi phỏng vấn System Design!):
1. **Bắt buộc chạy `Warm-up` trước khi bấm giờ:** Vài lượt chạy đầu tiên máy phải cấp phát bộ nhớ/biên dịch kernel GPU nên chậm bất thường → chạy nháp ~10 lượt bỏ đi rồi mới bấm giờ 100 lượt đo thật!
2. **Đừng chỉ báo trung bình (`Mean`) — hãy báo `P50` (trung vị) & `P95 / P99` (đuôi chậm):** Nếu 95% tin nhắn mất `5ms` nhưng 5% bị khựng `600ms`, người dùng vẫn thấy app lag!
3. **Tại sao ô tô chạy `80 km/h` ($\approx 22\text{ m/giây}$) cần Kiến trúc Lai (`Hybrid Edge + Cloud`)?**
   - **Tầng 1 — On-Device Edge (`ONNX INT8` trên điện thoại):** Chạy **`2 – 10 ms`**, tốn **`$0`**, hoạt động **100% offline kể cả khi xe chui vào hầm / cao tốc mất sóng!** (Xe mới đi được **`~0.2 mét`** là đã phân loại xong `SPAM / URGENT / BANKING`!).
   - **Tầng 2 — Cloud LLM (`Gemini FastAPI`):** Chạy **`600 – 1.200 ms`** (xe đi thêm ~`20 mét`), tốn tiền token — **chỉ gọi khi Tầng 1 xác nhận tin nhắn quan trọng cần tóm tắt tự nhiên hoặc trả lời sổ tay RAG phức tạp!**

---

# TIẾT 2 (Mở ở lượt sau): Thực Chiến Xuất Model, Tự Code `Quantization` & Benchmark `Latency ms` (`lab07_export_and_benchmark.py`)

Ở Tiết 2, ta sẽ tự tay code 3 `# TODO` (với bảng hướng dẫn chi tiết 4 món *Tại sao / Công thức / Tên hàm / Kotlin*):
1. Tự viết hàm **Symmetric `INT8` Quantize & Dequantize** để nhìn tận mắt sai số làm tròn & tỷ lệ nén `4×`.
2. Xuất mô hình PyTorch `MessageMLP` sang **file độc lập** (`.pt` TorchScript / `.onnx`) và đo kích thước thực tế trên đĩa (`KB / MB`).
3. Tự viết bộ **Benchmark Latency (`Warm-up`, `P50`, `P95`)** so găng **Local CPU (`FP32` vs `INT8`)** vs **GPU `mps`** vs **Cloud Gemini API (`~800ms`)** → lấy bảng số liệu đưa thẳng vào báo cáo trình TS. Bùi Thanh Hùng!
