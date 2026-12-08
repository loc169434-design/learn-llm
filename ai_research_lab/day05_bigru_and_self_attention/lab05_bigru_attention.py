from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split

# Tái sử dụng hàm chuẩn hóa tiếng Việt Ngày 01 & danh sách nhãn Ngày 02
DAY01_DIR = Path(__file__).resolve().parent.parent / "day01_tfidf_and_vn_text"
sys.path.insert(0, str(DAY01_DIR))
from lab01_tfidf_from_scratch import normalize_vn_message  # noqa: E402

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "vn_messages.csv"
LABEL_ORDER = ["URGENT", "BANKING", "NORMAL", "SPAM"]
PAD_ID = 0
UNK_ID = 1


def get_device() -> torch.device:
    """Ưu tiên GPU Apple Silicon (mps); nếu không có thì chạy CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_sentence(text: str, word_to_id: dict[str, int], max_len: int) -> list[int]:
    """Đổi 1 câu thành danh sách ID có đúng độ dài `max_len` (cắt nếu dài, đệm PAD_ID=0 nếu ngắn)."""
    tokens = normalize_vn_message(text)
    ids = [word_to_id.get(w, UNK_ID) for w in tokens[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


def build_vocab_and_encode(
    train_texts: list[str],
    test_texts: list[str],
    max_len: int = 20,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """
    TODO 1: Xây bộ từ điển `word_to_id` CHỈ TỪ `train_texts` (chống Data Leakage!)
    và mã hóa cả Train lẫn Test thành 2 mảng NumPy shape `(N, max_len)` kiểu `np.int64`.

    Hướng dẫn từng bước:
    1. Khởi tạo `word_to_id: dict[str, int] = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}`.
    2. Gom tất cả từ duy nhất trong `train_texts` (dùng `normalize_vn_message(t)`), sắp xếp `sorted(...)`,
       rồi gán ID liên tiếp `2, 3, 4, ...` vào `word_to_id` (bỏ qua nếu từ đã có).
    3. Gọi hàm có sẵn `encode_sentence(t, word_to_id, max_len)` cho từng câu trong `train_texts` và `test_texts`.
    4. Chuyển thành `np.array(..., dtype=np.int64)` và trả về `(word_to_id, X_train_ids, X_test_ids)`.
    """
    word_to_id: dict[str, int] = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    set_of_words = set()
    for text in train_texts:
        tokens = normalize_vn_message(text)
        set_of_words.update(tokens)
    for idx, word in enumerate(sorted(set_of_words), start=2):
        word_to_id[word] = idx
    X_train_ids = np.array([encode_sentence(t, word_to_id, max_len) for t in train_texts], dtype=np.int64)
    X_test_ids = np.array([encode_sentence(t, word_to_id, max_len) for t in test_texts], dtype=np.int64)
    return word_to_id, X_train_ids, X_test_ids

class SelfAttentionPooling(nn.Module):
    """
    TODO 2: Lớp Đèn pin Additive Self-Attention (cảm hứng từ bài GARN 2023 của TS. Bùi Thanh Hùng).

    Biến chuỗi đặc trưng 3D `gru_out` shape `(B, L, hidden_size)` thành:
      - `context`: vector đại diện câu 2D shape `(B, hidden_size)`
      - `attn_weights`: trọng số chú ý `α_i` 2D shape `(B, L)` (tổng mỗi hàng = 1.0, mọi ô `<PAD>` = 0.0!)

    Yêu cầu:
    1. Trong `__init__(self, hidden_size: int)`:
       - Gọi `super().__init__()`.
       - `self.attn = nn.Linear(hidden_size, hidden_size)` (tính W_a * h_t + b_a).
       - `self.v = nn.Linear(hidden_size, 1, bias=False)` (chấm 1 điểm số thô cho mỗi từ).
    2. Trong `forward(self, gru_out: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`:
       - `pad_mask` có shape `(B, L)` kiểu `bool` (`True` = từ thật, `False` = `<PAD>`).
       - Tính `scores = self.v(torch.tanh(self.attn(gru_out))).squeeze(-1)` -> shape `(B, L)`.
       - Che các ô `<PAD>` bằng `-1e9`: `scores = scores.masked_fill(~pad_mask, -1e9)`.
       - Chuẩn hóa thành trọng số đèn pin: `attn_weights = torch.softmax(scores, dim=1)` -> shape `(B, L)`.
       - Tính tổng có trọng số: `context = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)` -> shape `(B, hidden_size)`.
       - Trả về `(context, attn_weights)`.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)

    def forward(
        self,
        gru_out: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores =self.v(torch.tanh(self.attn(gru_out))).squeeze(-1)
        scores = scores.masked_fill(~pad_mask, -1e9)
        attn_weights = torch.softmax(scores, dim=1)
        context = torch.sum(gru_out * attn_weights.unsqueeze(-1), dim=1)
        return context, attn_weights

class BiGRUAttentionClassifier(nn.Module):
    """
    TODO 3: Ghép trọn bộ kiến trúc `Embedding -> Bi-GRU -> Self-Attention -> Dropout -> Linear`.

    Luồng shape đi qua mạng:
      token_ids (B, L)
        -> nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)      => (B, L, E)
        -> nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
                                                                        => gru_out (B, L, 2*H)
        -> SelfAttentionPooling(2 * hidden_dim)                         => context (B, 2*H), attn_weights (B, L)
        -> nn.Dropout(dropout)                                          => (B, 2*H)
        -> nn.Linear(2 * hidden_dim, num_classes)                       => logits (B, C)

    Lưu ý:
    - `nn.GRU(...)` trả về tuple 2 phần tử `(gru_out, h_n)` -> chỉ lấy `gru_out, _ = self.gru(emb)`.
    - Tạo mặt nạ từ thật: `pad_mask = token_ids != PAD_ID` (shape `(B, L)`, kiểu `bool`).
    - `forward(self, token_ids)` trả về tuple `(logits, attn_weights)` (KHÔNG gọi softmax lên `logits`!).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 32,
        num_classes: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_pooling = SelfAttentionPooling(2 * hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_dim, num_classes)
    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embedding(token_ids)
        gru_out, _ = self.gru(emb)
        pad_mask = token_ids != PAD_ID
        context, attn_weights = self.attn_pooling(gru_out, pad_mask)
        context = self.dropout(context)
        logits = self.classifier(context)
        return logits, attn_weights


def train_bigru(
    model: BiGRUAttentionClassifier,
    X_train_ids: np.ndarray,
    y_train_idx: np.ndarray,
    device: torch.device,
    lr: float = 8e-3,
    epochs: int = 120,
) -> list[float]:
    """Vòng lặp 5 dòng vàng PyTorch (tái sử dụng kiến thức Ngày 04)."""
    model.to(device)
    x_t = torch.tensor(X_train_ids, dtype=torch.long, device=device)
    y_t = torch.tensor(y_train_idx, dtype=torch.long, device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_history: list[float] = []

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        logits, _ = model(x_t)
        loss = criterion(logits, y_t)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    return loss_history


def evaluate_bigru(
    model: BiGRUAttentionClassifier,
    X_ids: np.ndarray,
    y_true_idx: np.ndarray,
    device: torch.device,
) -> dict:
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X_ids, dtype=torch.long, device=device)
        logits, _ = model(x_t)
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    return {
        "accuracy": float(accuracy_score(y_true_idx, preds)),
        "macro_f1": float(f1_score(y_true_idx, preds, average="macro", zero_division=0)),
        "urgent_recall": float(recall_score(y_true_idx, preds, labels=[0], average=None, zero_division=0)[0]),
    }


def explain_with_attention(
    model: BiGRUAttentionClassifier,
    text: str,
    word_to_id: dict[str, int],
    max_len: int,
    device: torch.device,
) -> None:
    """In dự đoán kèm Top từ khóa được đèn pin Self-Attention chiếu sáng nhất (XAI!)."""
    tokens = normalize_vn_message(text)[:max_len]
    ids = encode_sentence(text, word_to_id, max_len)

    model.eval()
    with torch.no_grad():
        x_t = torch.tensor([ids], dtype=torch.long, device=device)
        logits, attn = model(x_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        weights = attn.cpu().numpy()[0][: len(tokens)]

    pred_idx = int(np.argmax(probs))
    top_pairs = sorted(zip(tokens, weights), key=lambda p: p[1], reverse=True)[:4]
    highlights = ", ".join(f"'{w}' ({a:.1%})" for w, a in top_pairs)
    print(f"  [{LABEL_ORDER[pred_idx]:<7} | {probs[pred_idx]:.1%}] '{text}'")
    print(f"      🔦 Đèn pin Attention: {highlights}")


if __name__ == "__main__":
    device = get_device()
    print(f"Thiết bị chạy PyTorch: {device} (PyTorch {torch.__version__})")

    df = pd.read_csv(DATA_PATH)
    texts = df["text"].tolist()
    labels = df["label"].tolist()

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42, stratify=labels
    )
    label_to_idx = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    y_train_idx = np.array([label_to_idx[y] for y in y_train], dtype=np.int64)
    y_test_idx = np.array([label_to_idx[y] for y in y_test], dtype=np.int64)

    max_len = 20
    word_to_id, X_train_ids, X_test_ids = build_vocab_and_encode(X_train_text, X_test_text, max_len=max_len)
    assert word_to_id["<PAD>"] == 0 and word_to_id["<UNK>"] == 1
    assert X_train_ids.shape == (len(X_train_text), max_len)
    print(f"✓ Pass TODO 1 — Vocab size = {len(word_to_id)}, Train IDs = {X_train_ids.shape}, Test IDs = {X_test_ids.shape}")

    torch.manual_seed(42)
    model = BiGRUAttentionClassifier(vocab_size=len(word_to_id), embed_dim=32, hidden_dim=32, num_classes=4)
    sample_x = torch.tensor(X_train_ids[:2], dtype=torch.long)
    sample_logits, sample_attn = model(sample_x)
    assert sample_logits.shape == (2, 4), f"Sai shape logits: {sample_logits.shape}"
    assert sample_attn.shape == (2, max_len), f"Sai shape attn: {sample_attn.shape}"
    assert torch.allclose(sample_attn.sum(dim=1), torch.ones(2), atol=1e-5), "Tổng trọng số α_i mỗi câu phải bằng 1.0!"
    print(f"✓ Pass TODO 2 & 3 — logits={tuple(sample_logits.shape)}, attn={tuple(sample_attn.shape)}, sum(α)=1.00")

    loss_hist = train_bigru(model, X_train_ids, y_train_idx, device=device, lr=8e-3, epochs=120)
    tr_m = evaluate_bigru(model, X_train_ids, y_train_idx, device=device)
    te_m = evaluate_bigru(model, X_test_ids, y_test_idx, device=device)
    print(
        f"\nKết quả Bi-GRU + Self-Attention (120 epochs):\n"
        f"  Loss: {loss_hist[0]:.4f} -> {loss_hist[-1]:.4f}\n"
        f"  Train Acc = {tr_m['accuracy']:.1%} | Test Acc = {te_m['accuracy']:.1%} | "
        f"Macro-F1 = {te_m['macro_f1']:.3f} | URGENT Recall = {te_m['urgent_recall']:.1%}"
    )

    print("\n=== GIẢI THÍCH HỘP ĐEN XAI BẰNG ĐÈN PIN ATTENTION (BÀI GARN 2023) ===")
    demo_msgs = [
        "anh oi con sot cao qua dua di bv cap cuu gap",
        "TK 1903xxx vua tru 1500000 VND ma OTP 889912",
        "Tang voucher km giam gia 50% mua hang ngay hom nay",
    ]
    for msg in demo_msgs:
        explain_with_attention(model, msg, word_to_id, max_len, device)
