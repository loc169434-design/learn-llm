from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Tái sử dụng bộ dữ liệu Ngày 02 và mạng MessageMLP Ngày 04
LAB_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_ROOT / "day02_ml_classifiers_and_metrics"))
sys.path.insert(0, str(LAB_ROOT / "day04_pytorch_mlp_and_backprop"))

from lab02_ml_classifiers import LABEL_ORDER, prepare_train_test_vectors  # noqa: E402
from lab04_pytorch_mlp import MessageMLP, evaluate_model, train_pytorch_mlp  # noqa: E402

DATA_PATH = LAB_ROOT / "data" / "vn_messages.csv"
EXPORT_DIR = Path(__file__).resolve().parent / "exported_models"


def quantize_symmetric_int8(weights: np.ndarray) -> tuple[np.ndarray, float]:
    """
    TODO 1A: Nén ma trận trọng số FP32 (4 bytes/số) xuống INT8 (1 byte/số) — ép cân 4 lần!

    Đầu vào:
      - weights: mảng NumPy số thực (shape bất kỳ, kiểu float32/float64).

    Đầu ra:
      - tuple gồm 2 phần tử: (q_weights, scale)
        * q_weights: mảng NumPy kiểu int8, cùng shape với weights, giá trị trong [-127, 127].
        * scale: số thực float dương dùng để giải nén lại về sau.

    Công thức Symmetric Quantization:
      1. Tìm giá trị tuyệt đối lớn nhất `max_abs` trong toàn bộ mảng `weights`.
      2. Nếu `max_abs == 0.0`: trả về mảng toàn số 0 kiểu `int8` (cùng shape) và `scale = 1.0`.
      3. Tính hệ số quy đổi `scale = max_abs / 127.0`.
      4. Chia `weights` cho `scale`, làm tròn về số nguyên gần nhất, kẹp vào đoạn [-127, 127],
         rồi ép kiểu sang số nguyên 8-bit `int8`.
      5. Trả về `(q_weights, scale)`.
    """
    scale = 1.0
    max_abs = float(np.max(np.abs(weights)))
    if max_abs == 0.0:
        return np.zeros(weights.shape,dtype=np.int8),scale
    else:
        scale = max_abs / 127.0
        q_weight = np.clip(np.round(weights/scale),min=-127,max=127)
    return q_weight.astype(np.int8) ,scale 

def dequantize_symmetric_int8(q_weights: np.ndarray, scale: float) -> np.ndarray:
    """
    TODO 1B: Giải nén mảng số nguyên INT8 ngược lại thành số thực FP32 gần đúng để đo sai số làm tròn.

    Đầu vào:
      - q_weights: mảng NumPy kiểu int8.
      - scale: hệ số quy đổi float từ TODO 1A.

    Đầu ra:
      - mảng NumPy kiểu float32 tính bằng: q_weights (đổi sang float32) nhân với scale.
    """
    return q_weights.astype(np.float32) * scale


def export_torchscript_model(
    model: nn.Module,
    sample_input: torch.Tensor,
    output_path: Path,
) -> float:
    """
    TODO 2: Xuất mô hình PyTorch thành 1 file TorchScript `.pt` ĐỘC LẬP (chứa cả kiến trúc + trọng số)
    để chạy trên C++ / Edge mà không cần định nghĩa lại class Python!

    Đầu vào:
      - model: mạng PyTorch đã train xong (có thể đang nằm trên mps hoặc cpu).
      - sample_input: 1 Tensor mẫu có shape giống đầu vào thật, VD (1, 384).
      - output_path: đường dẫn Path nơi lưu file `.pt`.

    Yêu cầu:
      1. Tạo thư mục cha của `output_path` nếu chưa tồn tại.
      2. Đưa `model` và `sample_input` về CPU và bật chế độ đánh giá (`eval`) để tắt Dropout.
      3. Trong khối không tính đạo hàm (`no_grad`), dùng `torch.jit.trace(...)` để ghi lại đồ thị tính toán.
      4. Lưu mô hình đã trace xuống `str(output_path)`.
      5. Tính và trả về dung lượng file trên đĩa theo đơn vị KB (`số bytes / 1024.0`).
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu")
    model_cpu.eval()
    sample_cpu = sample_input.to("cpu")

    with torch.no_grad():
        traced_model = torch.jit.trace(model_cpu, sample_cpu)

    traced_model.save(str(output_path))
    return output_path.stat().st_size / 1024.0


def benchmark_latency_ms(
    fn: Callable[[], object],
    warmup: int = 10,
    runs: int = 100,
    sync_mps: bool = False,
) -> dict[str, float]:
    """
    TODO 3: Viết bộ bấm giờ Benchmark chuẩn Production (có Warm-up, đồng bộ GPU mps, báo Mean / P50 / P95).

    Đầu vào:
      - fn: hàm không tham số chạy đúng 1 lượt suy luận (Inference).
      - warmup: số lượt chạy nháp bỏ đi trước khi bấm giờ.
      - runs: số lượt đo thật.
      - sync_mps: nếu True (và máy có GPU mps) thì phải đồng bộ `torch.mps.synchronize()`
        trước khi bấm bắt đầu và trước khi bấm kết thúc!

    Đầu ra:
      - dict gồm 3 key làm tròn 3 chữ số thập phân (đơn vị mili-giây `ms`):
        `{"mean_ms": ..., "p50_ms": ..., "p95_ms": ...}`
    """
    use_mps_sync = True
    latencies_ms = []
    sync_mps = torch.backends.mps.is_available()
    if sync_mps:
        use_mps_sync = True
    else: 
        use_mps_sync = False
    if use_mps_sync:
        for _ in range(warmup):
            fn()
            torch.mps.synchronize()
    for _ in range(runs):
        if use_mps_sync:
            torch.mps.synchronize()
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            
    


    

    



    raise NotImplementedError("Hãy hoàn thiện TODO 3: benchmark_latency_ms")


def apply_simulated_int8_weights(model: MessageMLP) -> tuple[MessageMLP, float, float]:
    """
    Áp dụng nén -> giải nén INT8 lên toàn bộ ma trận trọng số của MessageMLP
    để kiểm tra thực tế: nén 4 lần có làm tụt độ chính xác hay không!
    """
    import copy

    q_model = copy.deepcopy(model).to("cpu")
    orig_bytes = 0
    quant_bytes = 0
    abs_errors: list[float] = []

    with torch.no_grad():
        for name, param in q_model.named_parameters():
            if "weight" not in name:
                continue
            w_np = param.detach().cpu().numpy().astype(np.float32)
            q_w, scale = quantize_symmetric_int8(w_np)
            assert q_w.dtype == np.int8, f"Kỳ vọng dtype int8, nhận được {q_w.dtype}"
            w_hat = dequantize_symmetric_int8(q_w, scale)

            orig_bytes += w_np.nbytes
            quant_bytes += q_w.nbytes
            abs_errors.append(float(np.mean(np.abs(w_np - w_hat))))
            param.copy_(torch.from_numpy(w_hat))

    compression_ratio = orig_bytes / max(quant_bytes, 1)
    mean_mae = float(np.mean(abs_errors))
    return q_model, compression_ratio, mean_mae


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    label_to_idx = {label: idx for idx, label in enumerate(LABEL_ORDER)}

    _, X_train_sparse, X_test_sparse, y_train, y_test = prepare_train_test_vectors(texts, labels)
    X_train = X_train_sparse.toarray().astype(np.float32)
    X_test = X_test_sparse.toarray().astype(np.float32)
    y_train_idx = np.array([label_to_idx[y] for y in y_train], dtype=np.int64)
    y_test_idx = np.array([label_to_idx[y] for y in y_test], dtype=np.int64)

    # 1. Tự kiểm tra nhanh TODO 1 với ví dụ số quen thuộc
    demo_w = np.array([0.0, 0.50, -1.27], dtype=np.float32)
    demo_q, demo_scale = quantize_symmetric_int8(demo_w)
    assert demo_q.dtype == np.int8 and int(demo_q[1]) == 50 and int(demo_q[2]) == -127
    demo_hat = dequantize_symmetric_int8(demo_q, demo_scale)
    assert np.allclose(demo_w, demo_hat, atol=1e-4)
    print(f"✓ Pass TODO 1 — Demo INT8 q={demo_q.tolist()}, scale={demo_scale:.4f}, nén {demo_w.nbytes / demo_q.nbytes:.1f}x")

    # 2. Train nhanh MessageMLP (Ngày 04) làm đối tượng thử nghiệm nén & xuất file
    torch.manual_seed(42)
    cpu_device = torch.device("cpu")
    model = MessageMLP(input_dim=X_train.shape[1], hidden_dim=64, num_classes=4, activation="gelu", dropout=0.3)
    train_pytorch_mlp(model, X_train, y_train_idx, device=cpu_device, lr=1e-2, epochs=120)
    fp32_metrics = evaluate_model(model, X_test, y_test_idx, device=cpu_device)

    # So sánh độ chính xác FP32 gốc vs sau khi ép cân INT8 (4x nhẹ hơn!)
    int8_model, ratio, mae = apply_simulated_int8_weights(model)
    int8_metrics = evaluate_model(int8_model, X_test, y_test_idx, device=cpu_device)
    print(
        f"\n=== SO SÁNH ĐỘ CHÍNH XÁC: FP32 GỐC vs NÉN INT8 ({ratio:.1f}x NHẸ HƠN) ===\n"
        f"  [FP32 gốc] Test Acc = {fp32_metrics['accuracy']:.1%} | Macro-F1 = {fp32_metrics['macro_f1']:.3f}\n"
        f"  [INT8 nén] Test Acc = {int8_metrics['accuracy']:.1%} | Macro-F1 = {int8_metrics['macro_f1']:.3f} "
        f"| Sai số trọng số MAE = {mae:.6f}"
    )

    # 3. Xuất file TorchScript độc lập & nạp lại kiểm tra sai lệch đầu ra = 0
    sample_x_cpu = torch.tensor(X_test[:1], dtype=torch.float32)
    export_path = EXPORT_DIR / "message_mlp_scripted.pt"
    size_kb = export_torchscript_model(model, sample_x_cpu, export_path)
    loaded_scripted = torch.jit.load(str(export_path), map_location="cpu")
    loaded_scripted.eval()

    model.eval()
    with torch.no_grad():
        orig_out = model(sample_x_cpu)
        loaded_out = loaded_scripted(sample_x_cpu)
    max_diff = float(torch.max(torch.abs(orig_out - loaded_out)).item())
    assert max_diff < 1e-5, f"Model xuất ra bị lệch kết quả: max_diff={max_diff}"
    print(f"\n✓ Pass TODO 2 — Xuất thành công {export_path.name} ({size_kb:.1f} KB), max_diff = {max_diff:.2e}")

    # 4. Benchmark Độ Trễ (1 tin nhắn đơn lẻ của tài xế — 100 lượt chạy sau 10 lượt Warm-up!)
    print("\n=== BENCHMARK ĐỘ TRỄ (LATENCY) CHO 1 TIN NHẮN TÀI XẾ (XE CHẠY 80 KM/H = 22.2 M/S) ===")

    def run_pytorch_cpu() -> torch.Tensor:
        with torch.no_grad():
            return model(sample_x_cpu)

    def run_torchscript_cpu() -> torch.Tensor:
        with torch.no_grad():
            return loaded_scripted(sample_x_cpu)

    cpu_stat = benchmark_latency_ms(run_pytorch_cpu, warmup=15, runs=200, sync_mps=False)
    ts_stat = benchmark_latency_ms(run_torchscript_cpu, warmup=15, runs=200, sync_mps=False)

    rows = [
        ("PyTorch MLP (CPU FP32)", cpu_stat),
        ("TorchScript Export (.pt CPU)", ts_stat),
    ]

    if torch.backends.mps.is_available():
        mps_device = torch.device("mps")
        model_mps = MessageMLP(input_dim=X_train.shape[1], hidden_dim=64, num_classes=4, activation="gelu")
        model_mps.load_state_dict(model.state_dict())
        model_mps.to(mps_device).eval()
        sample_x_mps = sample_x_cpu.to(mps_device)

        def run_pytorch_mps() -> torch.Tensor:
            with torch.no_grad():
                return model_mps(sample_x_mps)

        mps_stat = benchmark_latency_ms(run_pytorch_mps, warmup=15, runs=200, sync_mps=True)
        rows.append(("PyTorch MLP (GPU MPS, batch=1)", mps_stat))

    for name, st in rows:
        dist_m = 22.22 * (st["p95_ms"] / 1000.0)
        print(
            f"  {name:<32} | Mean: {st['mean_ms']:6.3f} ms | "
            f"P50: {st['p50_ms']:6.3f} ms | P95: {st['p95_ms']:6.3f} ms "
            f"(xe đi {dist_m:.4f} m)"
        )
    print(f"  {'Cloud Gemini API (tham chiếu)':<32} | Mean: ~850.0 ms | (xe đi ~18.89 m · cần 4G · tốn token)")
