from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "vn_messages.csv"
LABEL_ORDER = ["URGENT", "BANKING", "NORMAL", "SPAM"]
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_device() -> torch.device:
    """Ưu tiên GPU Apple Silicon (mps); nếu không có thì chạy CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def masked_mean_pooling(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    TODO 1: Gom chuỗi vector đầu ra của Transformer thành 1 vector đại diện câu,
    CHỈ tính trung bình trên các token thật (bỏ qua toàn bộ ô đệm <PAD>!).

    Đầu vào:
      - last_hidden_state: Tensor 3D shape (B, L, D) — vector ngữ cảnh của từng token.
      - attention_mask:    Tensor 2D shape (B, L)    — 1 là token thật, 0 là <PAD>.

    Đầu ra:
      - sentence_embeddings: Tensor 2D shape (B, D) — mỗi câu còn đúng 1 vector D chiều.

    Công thức toán học (nhớ quy tắc bảng điểm 4 môn thi / 10 dòng):
      1. Mở rộng chiều mặt nạ từ (B, L) lên (B, L, 1) và đổi sang số thực float để nhân được với (B, L, D).
      2. Nhân từng vị trí token với mặt nạ (ô <PAD> bị nhân 0 -> triệt tiêu) rồi cộng dọc theo chiều chuỗi L -> shape (B, D).
      3. Đếm tổng số token thật của từng câu theo chiều L (giữ 2D shape (B, 1)) và kẹp cận dưới tối thiểu 1e-9 để không bao giờ chia cho 0.
      4. Lấy tổng vector ở bước 2 chia cho số token thật ở bước 3 -> trả về (B, D).
    """
    mask = attention_mask.unsqueeze(-1).float()
    summed = torch.sum(last_hidden_state * mask, dim= 1)
    counts = torch.sum(mask,dim=1).clamp(min=1e-9)
    return summed/counts


class TransformerMessageClassifier(nn.Module):
    """
    TODO 2: Xây bộ phân loại tin nhắn dựa trên Pretrained Transformer Backbone + Đầu Linear.

    Luồng dữ liệu & Shape:
      input_ids (B, L), attention_mask (B, L)
        -> Pretrained Backbone (AutoModel)     => last_hidden_state (B, L, D)
        -> masked_mean_pooling(...)            => sentence_vec (B, D)
        -> Dropout(dropout)                    => (B, D)
        -> Linear(D, num_classes)              => logits (B, C)

    Yêu cầu:
      1. Trong __init__:
         - Gọi hàm khởi tạo lớp cha.
         - Nạp bộ não Pre-trained từ HuggingFace theo tên `model_name`.
         - Nếu `freeze_backbone` là True: khóa toàn bộ tham số của Backbone để Autograd không cập nhật chúng.
         - Lấy kích thước chiều ẩn D từ cấu hình của Backbone (`config.hidden_size`).
         - Tạo lớp Dropout và lớp phân loại Linear từ D ra `num_classes`.
      2. Trong forward(input_ids, attention_mask):
         - Cho đi qua Backbone để lấy `last_hidden_state`.
         - Gom thành vector câu bằng `masked_mean_pooling`.
         - Đưa qua Dropout rồi lớp phân loại và trả về `logits` thô (KHÔNG gọi Softmax!).
    """

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_classes: int = 4,
        freeze_backbone: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # attn_implementation="eager" tránh lỗi PyTorch MPS chưa hỗ trợ dropout trong SDPA
        self.encoder = AutoModel.from_pretrained(model_name, attn_implementation="eager")
        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden = outputs.last_hidden_state
        sentence_vec = masked_mean_pooling(last_hidden, attention_mask)
        sentence_vec = self.dropout(sentence_vec)
        return self.classifier(sentence_vec)


def train_transformer(
    model: TransformerMessageClassifier,
    train_encodings: dict[str, torch.Tensor],
    y_train_idx: np.ndarray,
    device: torch.device,
    lr: float = 3e-5,
    epochs: int = 18,
) -> list[float]:
    """
    TODO 3: Huấn luyện (Freeze hoặc Fine-tune) bằng AdamW và vòng lặp 5 dòng vàng PyTorch.

    Đầu vào:
      - model: đối tượng TransformerMessageClassifier
      - train_encodings: dict từ AutoTokenizer chứa 2 Tensor "input_ids" và "attention_mask"
      - y_train_idx: mảng nhãn nguyên (N,)
      - device: thiết bị chạy (mps hoặc cpu)

    Yêu cầu:
      1. Đưa model và 3 Tensor (input_ids, attention_mask, nhãn y kiểu long) lên `device`.
      2. Khởi tạo hàm mất mát CrossEntropyLoss.
      3. Khởi tạo bộ tối ưu AdamW CHỈ truyền vào những tham số đang mở khóa (requires_grad là True),
         dùng tốc độ học `lr` và `weight_decay=1e-2`.
      4. Bật chế độ huấn luyện cho model, lặp `epochs` vòng với đủ 5 bước:
         Xóa grad cũ -> Forward -> Tính Loss -> Backward -> Step, lưu giá trị số thực của Loss vào list.
      5. Trả về danh sách lịch sử Loss.
    """
    model.to(device)
    input_ids = train_encodings["input_ids"].to(device)
    attention_mask = train_encodings["attention_mask"].to(device)
    y_t = torch.tensor(y_train_idx, dtype=torch.long, device=device)
    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-2)


    loss_history: list[float] = []
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    return loss_history


def evaluate_transformer(
    model: TransformerMessageClassifier,
    encodings: dict[str, torch.Tensor],
    y_true_idx: np.ndarray,
    device: torch.device,
) -> dict:
    """Chấm điểm tập Train/Test đúng chuẩn Production (eval + no_grad + .cpu().numpy())."""
    model.eval()
    with torch.no_grad():
        input_ids = encodings["input_ids"].to(device)
        attention_mask = encodings["attention_mask"].to(device)
        logits = model(input_ids, attention_mask)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    return {
        "accuracy": float(accuracy_score(y_true_idx, preds)),
        "macro_f1": float(f1_score(y_true_idx, preds, average="macro", zero_division=0)),
        "urgent_recall": float(recall_score(y_true_idx, preds, labels=[0], average=None, zero_division=0)[0]),
    }


if __name__ == "__main__":
    device = get_device()
    print(f"Thiết bị chạy PyTorch: {device} (PyTorch {torch.__version__})")

    # 1. Tự kiểm tra TODO 1 bằng ví dụ bảng điểm 4 môn thật + 2 ô <PAD>!
    demo_hidden = torch.tensor(
        [[[8.0, 8.0], [9.0, 9.0], [7.0, 7.0], [8.0, 8.0], [99.0, 99.0], [99.0, 99.0]]]
    )
    demo_mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    pooled = masked_mean_pooling(demo_hidden, demo_mask)
    assert pooled.shape == (1, 2), f"Sai shape pooling: {pooled.shape}"
    assert torch.allclose(pooled, torch.tensor([[8.0, 8.0]])), f"Bị dính <PAD>! Nhận được {pooled}"
    print(f"✓ Pass TODO 1 — Masked Mean Pooling chuẩn 100%: {pooled.tolist()} (đã loại sạch ô 99.0 <PAD>!)")

    # 2. Nạp dữ liệu & chia đúng 36 Train / 12 Test (cùng seed=42 với Ngày 02–05 để so công bằng!)
    df = pd.read_csv(DATA_PATH)
    texts = df["text"].tolist()
    labels = df["label"].tolist()
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    label_to_idx = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    y_train_idx = np.array([label_to_idx[y] for y in y_train], dtype=np.int64)
    y_test_idx = np.array([label_to_idx[y] for y in y_test], dtype=np.int64)

    print(f"\nĐang nạp Tokenizer & Pretrained Backbone: {MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_enc = tokenizer(X_train_text, padding=True, truncation=True, max_length=64, return_tensors="pt")
    test_enc = tokenizer(X_test_text, padding=True, truncation=True, max_length=64, return_tensors="pt")
    print(f"✓ Subword Tokenized — Train: {tuple(train_enc['input_ids'].shape)}, Test: {tuple(test_enc['input_ids'].shape)}")

    # 3. Thí nghiệm đối chứng Transfer Learning: Freeze Backbone vs Fine-tune nhẹ (lr = 3e-5)!
    print("\n=== THÍ NGHIỆM TRANSFER LEARNING: FREEZE BACKBONE vs FINE-TUNE (lr=3e-5) ===")
    experiments = [
        ("FREEZE (Feature Extraction)", True, 2e-2, 60),
        ("FINE-TUNE (Toàn bộ, lr=3e-5)", False, 3e-5, 20),
    ]
    best_model: TransformerMessageClassifier | None = None
    best_f1 = -1.0

    for exp_name, freeze_flag, lr, epochs in experiments:
        torch.manual_seed(42)
        model = TransformerMessageClassifier(model_name=MODEL_NAME, num_classes=4, freeze_backbone=freeze_flag)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())

        loss_hist = train_transformer(model, train_enc, y_train_idx, device=device, lr=lr, epochs=epochs)
        tr_m = evaluate_transformer(model, train_enc, y_train_idx, device=device)
        te_m = evaluate_transformer(model, test_enc, y_test_idx, device=device)

        print(
            f"  [{exp_name}]\n"
            f"    Tham số đang học: {trainable_params:,} / {total_params:,} | "
            f"Loss: {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}\n"
            f"    Train Acc: {tr_m['accuracy']:.1%} | Test Acc: {te_m['accuracy']:.1%} | "
            f"Macro-F1: {te_m['macro_f1']:.3f} | URGENT Recall: {te_m['urgent_recall']:.1%}"
        )
        if te_m["macro_f1"] >= best_f1:
            best_f1 = te_m["macro_f1"]
            best_model = model

    # 4. Bài test "Hạ đo ván <UNK>": 4 câu MỚI TINH dùng từ đồng nghĩa chưa từng có trong 36 câu Train!
    assert best_model is not None
    synonym_msgs = [
        "Bà nội bị ngã phải nhập viện ngay lập tức anh ơi!",
        "Tài khoản Vietcombank vừa ghi nợ 2.500.000 đ giao dịch thẻ",
        "Đừng vội nhé anh cứ lái xe thong thả về ăn tối",
        "Ưu đãi cực sốc tặng phiếu mua sắm giảm nửa giá duy nhất hôm nay",
    ]
    syn_enc = tokenizer(synonym_msgs, padding=True, truncation=True, max_length=64, return_tensors="pt")
    best_model.eval()
    with torch.no_grad():
        logits = best_model(syn_enc["input_ids"].to(device), syn_enc["attention_mask"].to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()

    print("\n=== THỬ THÁCH TỪ ĐỒNG NGHĨA CHƯA TỪNG CÓ TRONG 36 CÂU TRAIN ===")
    for msg, prob_row in zip(synonym_msgs, probs):
        pred_idx = int(np.argmax(prob_row))
        print(f"  [{LABEL_ORDER[pred_idx]:<7} | tự tin {prob_row[pred_idx]:.1%}] {msg}")
