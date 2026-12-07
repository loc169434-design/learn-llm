from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score

# Tái sử dụng bộ tách Train/Test chống Data Leakage từ Ngày 02 (dùng bộ chuẩn hóa tiếng Việt Ngày 01!)
DAY02_DIR = Path(__file__).resolve().parent.parent / "day02_ml_classifiers_and_metrics"
sys.path.insert(0, str(DAY02_DIR))
from lab02_ml_classifiers import LABEL_ORDER, prepare_train_test_vectors  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "vn_messages.csv"


def get_device() -> torch.device:
    """Ưu tiên GPU Apple Silicon (mps); nếu không có thì chạy CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class MessageMLP(nn.Module):
    """
    TODO 1: Tự thiết kế mạng Nơ-ron 2 tầng (MLP) bằng PyTorch `nn.Module`.

    Kiến trúc mạng:
        Input (input_dim) -> Linear(input_dim, hidden_dim) -> Activation -> Dropout -> Linear(hidden_dim, num_classes)

    Yêu cầu:
    1. Trong `__init__(self, input_dim, hidden_dim, num_classes, activation="gelu", dropout=0.3)`:
       - BẮT BUỘC gọi `super().__init__()` đầu tiên!
       - Tạo lớp tuyến tính 1: `self.fc1` từ `input_dim` -> `hidden_dim`.
       - Tạo lớp kích hoạt `self.act` theo tham số `activation`:
         * `"gelu"`   -> `nn.GELU()`
         * `"relu"`   -> `nn.ReLU()`
         * `"linear"` -> `nn.Identity()` (để chạy thí nghiệm đối chứng khi TẮT phi tuyến!)
         * Ngoài 3 giá trị trên -> `raise ValueError(...)`.
       - Tạo lớp chống học vẹt `self.dropout` với xác suất `dropout`.
       - Tạo lớp tuyến tính 2: `self.fc2` từ `hidden_dim` -> `num_classes`.
    2. Trong `forward(self, x: torch.Tensor) -> torch.Tensor`:
       - Cho `x` đi lần lượt qua `fc1 -> act -> dropout -> fc2`.
       - Trả về điểm thô `logits` (shape: N x num_classes) — TUYỆT ĐỐI KHÔNG gọi `softmax` ở đây!
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        activation: str = "gelu",
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if activation == "gelu":
            self.act: nn.Module = nn.GELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        elif activation == "linear":
            self.act = nn.Identity()
        else:
            raise ValueError(f"Activation {activation} is not supported.")

        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits
def train_pytorch_mlp(
    model: nn.Module,
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    device: torch.device,
    lr: float = 1e-2,
    epochs: int = 120,
) -> list[float]:
    """
    TODO 2: Tự viết vòng lặp huấn luyện 5 dòng vàng của PyTorch (thay 100% đạo hàm tay Ngày 03!).

    Yêu cầu từng bước:
    1. Đưa `model` lên thiết bị `device` (`.to(device)`).
    2. Chuyển `X_train` thành `torch.Tensor` kiểu `torch.float32` và `y_train_idx` thành kiểu `torch.long`,
       đưa cả 2 lên `device`.
    3. Khởi tạo:
       - `criterion = nn.CrossEntropyLoss()`
       - `optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)`
    4. Bật chế độ huấn luyện `model.train()` (để Dropout hoạt động).
    5. Tạo danh sách `loss_history: list[float] = []`, lặp `epochs` lần, mỗi vòng chạy đúng 5 dòng bất hủ:
       - Xóa sạch đạo hàm cũ (`zero_grad`)
       - Forward Pass ra `logits`
       - Tính `loss = criterion(logits, y_t)`
       - Backward Pass (`loss.backward()`) — Autograd tự tính toàn bộ grad!
       - Update Step (`optimizer.step()`) — Adam tự cập nhật W1, b1, W2, b2!
       - Lưu `float(loss.item())` vào `loss_history`.
    6. Trả về `loss_history`.
    """
    mps = model.to(device)
    X_train = torch.from_numpy(X_train).float().to(device)
    y_train_idx = torch.from_numpy(y_train_idx).long().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mps.parameters(), lr=lr, weight_decay=1e-3)
    loss_history: list[float] = []
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = model(X_train)
        loss = criterion(logits, y_train_idx)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))
    return loss_history

def evaluate_model(
    model: nn.Module,
    X: np.ndarray,
    y_true_idx: np.ndarray,
    device: torch.device,
) -> dict:
    """
    TODO 3: Đánh giá mô hình đúng chuẩn Production (tắt Dropout & tắt đồ thị đạo hàm).

    Yêu cầu từng bước:
    1. Bật chế độ đánh giá `model.eval()` để tắt Dropout.
    2. Bọc khối tính dự đoán trong `with torch.no_grad():`
       - Chuyển `X` sang tensor `torch.float32` trên `device`.
       - Tính `logits = model(X_t)`.
       - Lấy nhãn dự đoán bằng `torch.argmax(logits, dim=1)`.
       - Đưa kết quả về mảng NumPy trên CPU (`.cpu().numpy()`).
    3. Tính các chỉ số đánh giá bằng `sklearn.metrics`:
       - `accuracy = float(accuracy_score(y_true_idx, preds))`
       - `macro_f1 = float(f1_score(y_true_idx, preds, average="macro", zero_division=0))`
       - `urgent_recall = float(recall_score(y_true_idx, preds, labels=[0], average=None, zero_division=0)[0])`
    4. Trả về dict:
       `{"accuracy": accuracy, "macro_f1": macro_f1, "urgent_recall": urgent_recall, "preds": preds}`
    """
    model.eval()
    with torch.no_grad():
        X_t = torch.tensor(X, dtype=torch.float32, device=device)
        logits = model(X_t)
        pred_t  = torch.argmax(logits, dim=1)
        preds = pred_t.cpu().numpy() # ???
    #3
    accuracy = float(accuracy_score(y_true_idx, preds))
    macro_f1 = float(f1_score(y_true_idx, preds, average="macro", zero_division=0))
    urgent_recall = float(recall_score(y_true_idx, preds, labels=[0], average=None, zero_division=0)[0])
    return {"accuracy": accuracy, "macro_f1": macro_f1, "urgent_recall": urgent_recall, "preds": preds}


if __name__ == "__main__":
    device = get_device()
    print(f"Thiết bị chạy PyTorch: {device} (PyTorch {torch.__version__})")

    df = pd.read_csv(DATA_PATH)
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    label_to_idx = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    vectorizer, X_train_sparse, X_test_sparse, y_train, y_test = prepare_train_test_vectors(texts, labels)

    X_train = X_train_sparse.toarray()
    X_test = X_test_sparse.toarray()
    y_train_idx = np.array([label_to_idx[y] for y in y_train])
    y_test_idx = np.array([label_to_idx[y] for y in y_test])

    input_dim = X_train.shape[1]
    num_classes = len(LABEL_ORDER)

    # Kiểm tra nhanh TODO 1 (shape đầu ra)
    torch.manual_seed(42)
    check_model = MessageMLP(input_dim=input_dim, hidden_dim=64, num_classes=num_classes, activation="gelu")
    sample_out = check_model(torch.zeros((4, input_dim), dtype=torch.float32))
    assert sample_out.shape == (4, num_classes), f"Sai shape đầu ra: {sample_out.shape}"
    print(f"✓ Pass TODO 1 — MessageMLP output shape = {tuple(sample_out.shape)}")

    # Mini Ablation Study: So sánh Tắt phi tuyến (linear) vs ReLU vs GELU!
    print("\n=== THÍ NGHIỆM ĐỐI CHỨNG (ABLATION STUDY): LINEAR vs ReLU vs GELU ===")
    best_model: MessageMLP | None = None
    best_f1 = -1.0

    for act_name in ["linear", "relu", "gelu"]:
        torch.manual_seed(42)
        model = MessageMLP(input_dim=input_dim, hidden_dim=64, num_classes=num_classes, activation=act_name, dropout=0.3)
        loss_hist = train_pytorch_mlp(model, X_train, y_train_idx, device=device, lr=1e-2, epochs=120)
        train_metrics = evaluate_model(model, X_train, y_train_idx, device=device)
        test_metrics = evaluate_model(model, X_test, y_test_idx, device=device)

        print(
            f"  [{act_name.upper():<6}] Loss: {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f} | "
            f"Train Acc: {train_metrics['accuracy']:.1%} | "
            f"Test Acc: {test_metrics['accuracy']:.1%} | "
            f"Macro-F1: {test_metrics['macro_f1']:.3f} | "
            f"URGENT Recall: {test_metrics['urgent_recall']:.1%}"
        )
        if test_metrics["macro_f1"] >= best_f1:
            best_f1 = test_metrics["macro_f1"]
            best_model = model

    # Thử dự đoán kèm % xác suất Softmax trên 3 tin nhắn mới (chưa từng thấy!)
    assert best_model is not None
    unseen_messages = [
        "anh oi con sot cao qua dua di bv cap cuu gap",
        "TK 1903xxx vua tru 1500000 VND thanh toan hoa don dien",
        "Tang voucher giam gia 50% mua hang ngay hom nay",
    ]
    # vectorizer đã gắn sẵn tokenizer=normalize_vn_message từ Ngày 02 nên truyền thẳng chuỗi thô!
    X_unseen = vectorizer.transform(unseen_messages).toarray()

    best_model.eval()
    with torch.no_grad():
        logits = best_model(torch.tensor(X_unseen, dtype=torch.float32, device=device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    print("\n=== DỰ ĐOÁN TIN NHẮN MỚI (CHỈ DÙNG SOFTMAX LÚC INFERENCE!) ===")
    for msg, prob_row in zip(unseen_messages, probs):
        pred_idx = int(np.argmax(prob_row))
        print(f"  [{LABEL_ORDER[pred_idx]:<7} | tự tin {prob_row[pred_idx]:.1%}] {msg}")
