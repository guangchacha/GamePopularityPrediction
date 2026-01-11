"""
衰退分类训练：同一脚本支持 LSTM 与 Transformer，并输出评估指标与预警列表（无主题，仅情绪/元数据）。
"""
import os
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from decline_dataset import make_decline_windows
from ts_dataset import standardize_features

DATA_PATH = os.path.join("processed", "dataset_weekly_with_features.csv")
LOOKBACK = 12
HORIZON = 4
DELTA = 0.2
BATCH_SIZE = 256
EPOCHS = 20
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_TYPE = os.getenv("MODEL_TYPE", "lstm")  # lstm | transformer
FEATURE_GROUP = os.getenv("FEATURE_GROUP", "full_no_topic")  # h_only, h_sent, full_no_topic

PROGRESS_EVERY_BATCH = 200
WARN_THRESHOLD = 0.5
MIN_SAMPLES_PER_APP = 3


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout
        )
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).squeeze(-1)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos(x)
        x = self.encoder(x)
        last = x[:, -1, :]
        return self.head(last).squeeze(-1)


def eval_loop(model, loader, loss_fn):
    model.eval()
    total_loss = 0.0
    total = 0
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            total_loss += loss.item() * len(xb)
            total += len(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(yb.cpu().numpy())

    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(labels, probs)
    except ValueError:
        auc = float("nan")

    return total_loss / total, acc, prec, rec, f1, auc, probs, labels


def main():
    start = time.time()
    print("加载数据...")
    df = pd.read_csv(DATA_PATH)

    print("构建窗口与标签...")
    X, y, splits, feature_cols, meta = make_decline_windows(
        df, LOOKBACK, HORIZON, DELTA, feature_group=FEATURE_GROUP
    )
    print(f"feature_group={FEATURE_GROUP}, feature_dim={len(feature_cols)}")

    train_idx = splits == 0
    val_idx = splits == 1
    test_idx = splits == 2

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    print(f"samples: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    print("特征标准化...")
    X_train, X_val, X_test, mean, std = standardize_features(X_train, X_val, X_test)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.float32)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    if MODEL_TYPE == "transformer":
        model = TransformerClassifier(input_dim=X_train.shape[-1]).to(DEVICE)
    else:
        model = LSTMClassifier(input_dim=X_train.shape[-1]).to(DEVICE)

    pos_weight = (len(y_train) - y_train.sum()) / max(1, y_train.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        for step, (xb, yb) in enumerate(train_loader, 1):
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
            total += len(xb)
            if step % PROGRESS_EVERY_BATCH == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss={loss.item():.4f}")

        val_loss, acc, prec, rec, f1, auc, _, _ = eval_loop(model, val_loader, loss_fn)
        print(f"epoch {epoch}: train_loss={epoch_loss/total:.4f} val_loss={val_loss:.4f} val_f1={f1:.4f} val_auc={auc:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), f"{MODEL_TYPE}_decline_best.pt")

    test_loss, acc, prec, rec, f1, auc, probs, labels = eval_loop(model, test_loader, loss_fn)
    print(f"test: loss={test_loss:.4f} acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f} auc={auc:.4f}")

    # 输出样本级预测
    meta_test = [m for m, s in zip(meta, splits) if s == 2]
    pred_df = pd.DataFrame({
        "app_id": [m[0] for m in meta_test],
        "week_start": [m[1] for m in meta_test],
        "prob": probs,
        "label": labels,
    })
    out_pred = os.path.join("processed", f"decline_predictions_{MODEL_TYPE}_{FEATURE_GROUP}.csv")
    pred_df.to_csv(out_pred, index=False)

    # 预警 app_id 列表
    warn = pred_df.groupby("app_id")["prob"].agg(["mean", "count"]).reset_index()
    warn = warn[(warn["mean"] >= WARN_THRESHOLD) & (warn["count"] >= MIN_SAMPLES_PER_APP)]
    out_warn = os.path.join("processed", f"decline_warn_app_ids_{MODEL_TYPE}_{FEATURE_GROUP}.csv")
    warn.to_csv(out_warn, index=False)

    print(f"output: {out_pred}")
    print(f"output: {out_warn}")
    print(f"elapsed: {(time.time() - start)/60:.1f} min")


if __name__ == "__main__":
    main()
