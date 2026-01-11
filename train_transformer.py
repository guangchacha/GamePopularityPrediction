"""
Transformer 多任务训练：预测 H_t 与 P_t 的多步序列（无主题，仅情绪/元数据）。
"""
import os
import math
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ts_dataset import make_windows, standardize_features

DATA_PATH = os.path.join("processed", "dataset_weekly_with_features.csv")
LOOKBACK = 12
HORIZON = 4
BATCH_SIZE = 256
EPOCHS = 20
LR = 1e-3
ALPHA = 1.0
BETA = 1.0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURE_GROUP = os.getenv("FEATURE_GROUP", "full_no_topic")  # h_only, h_sent, full_no_topic
PROGRESS_EVERY_BATCH = 200


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class TransformerForecast(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1, horizon=4):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_h = nn.Linear(d_model, horizon)
        self.head_p = nn.Linear(d_model, horizon)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos(x)
        x = self.encoder(x)
        last = x[:, -1, :]
        return self.head_h(last), self.head_p(last)


def eval_loop(model, loader, loss_fn_h, loss_fn_p):
    model.eval()
    total_loss = 0.0
    total = 0
    mae_h = 0.0
    mae_p = 0.0
    with torch.no_grad():
        for xb, yh, yp in loader:
            xb = xb.to(DEVICE)
            yh = yh.to(DEVICE)
            yp = yp.to(DEVICE)
            pred_h, pred_p = model(xb)
            loss_h = loss_fn_h(pred_h, yh)
            loss_p = loss_fn_p(pred_p, yp)
            loss = ALPHA * loss_h + BETA * loss_p
            total_loss += loss.item() * len(xb)
            total += len(xb)
            mae_h += torch.mean(torch.abs(pred_h - yh)).item() * len(xb)
            mae_p += torch.mean(torch.abs(pred_p - yp)).item() * len(xb)
    return total_loss / total, mae_h / total, mae_p / total


def main():
    start = time.time()
    print("加载数据...")
    df = pd.read_csv(DATA_PATH)

    print("构建窗口...")
    X, y_h, y_p, splits, feature_cols = make_windows(
        df, LOOKBACK, HORIZON, feature_group=FEATURE_GROUP
    )
    print(f"feature_group={FEATURE_GROUP}, feature_dim={len(feature_cols)}")
    train_idx = splits == 0
    val_idx = splits == 1
    test_idx = splits == 2

    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_h_train, y_h_val, y_h_test = y_h[train_idx], y_h[val_idx], y_h[test_idx]
    y_p_train, y_p_val, y_p_test = y_p[train_idx], y_p[val_idx], y_p[test_idx]
    print(f"samples: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    print("特征标准化...")
    X_train, X_val, X_test, mean, std = standardize_features(X_train, X_val, X_test)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_h_train, dtype=torch.float32),
            torch.tensor(y_p_train, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val, dtype=torch.float32),
            torch.tensor(y_h_val, dtype=torch.float32),
            torch.tensor(y_p_val, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_h_test, dtype=torch.float32),
            torch.tensor(y_p_test, dtype=torch.float32),
        ),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = TransformerForecast(input_dim=X_train.shape[-1], horizon=HORIZON).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn_h = nn.SmoothL1Loss()
    loss_fn_p = nn.SmoothL1Loss()

    best_val = float("inf")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        total = 0
        for step, (xb, yh, yp) in enumerate(train_loader, 1):
            xb = xb.to(DEVICE)
            yh = yh.to(DEVICE)
            yp = yp.to(DEVICE)
            optimizer.zero_grad()
            pred_h, pred_p = model(xb)
            loss_h = loss_fn_h(pred_h, yh)
            loss_p = loss_fn_p(pred_p, yp)
            loss = ALPHA * loss_h + BETA * loss_p
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(xb)
            total += len(xb)
            if step % PROGRESS_EVERY_BATCH == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss={loss.item():.4f}")

        val_loss, val_mae_h, val_mae_p = eval_loop(model, val_loader, loss_fn_h, loss_fn_p)
        print(f"epoch {epoch}: train_loss={epoch_loss/total:.4f} val_loss={val_loss:.4f} val_mae_h={val_mae_h:.4f} val_mae_p={val_mae_p:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "transformer_best.pt")

    test_loss, test_mae_h, test_mae_p = eval_loop(model, test_loader, loss_fn_h, loss_fn_p)
    print(f"test: loss={test_loss:.4f} mae_h={test_mae_h:.4f} mae_p={test_mae_p:.4f}")
    print(f"elapsed: {(time.time() - start)/60:.1f} min")


if __name__ == "__main__":
    main()
