"""
逐步误差评估：输出 t+1 ... t+K 的 MAE（热度/口碑），支持 LSTM/Transformer（无主题版）。
生成 processed/step_eval_lstm.csv 与 processed/step_eval_transformer.csv。
"""
import os
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ts_dataset import make_windows, standardize_features

DATA = os.path.join("processed", "dataset_weekly_with_features.csv")
HORIZON, LOOKBACK = 4, 12
FEATURE_GROUP = "full_no_topic"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LSTMForecast(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, num_layers=2, dropout=0.1, horizon=4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout
        )
        self.head_h = nn.Linear(hidden_dim, horizon)
        self.head_p = nn.Linear(hidden_dim, horizon)

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head_h(last), self.head_p(last)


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


def eval_step(model, loader):
    model.eval()
    all_h, all_p = [], []
    with torch.no_grad():
        for xb, yh, yp in loader:
            xb = xb.to(DEVICE)
            yh = yh.to(DEVICE)
            yp = yp.to(DEVICE)
            ph, pp = model(xb)
            all_h.append((ph.cpu().numpy(), yh.cpu().numpy()))
            all_p.append((pp.cpu().numpy(), yp.cpu().numpy()))
    ph, yh = map(np.concatenate, zip(*all_h))
    pp, yp = map(np.concatenate, zip(*all_p))
    diff_h = ph - yh
    diff_p = pp - yp
    mae_h = np.mean(np.abs(diff_h), axis=0)  # per step
    mae_p = np.mean(np.abs(diff_p), axis=0)
    rmse_h = np.sqrt(np.mean(diff_h**2, axis=0))
    rmse_p = np.sqrt(np.mean(diff_p**2, axis=0))

    def smooth_l1(x):
        beta = 1.0
        abs_x = np.abs(x)
        return np.where(abs_x < beta, 0.5 * (x ** 2) / beta, abs_x - 0.5 * beta)

    l1_h = smooth_l1(diff_h)
    l1_p = smooth_l1(diff_p)
    loss_h = np.mean(l1_h, axis=0)
    loss_p = np.mean(l1_p, axis=0)

    return mae_h, mae_p, rmse_h, rmse_p, loss_h, loss_p


def run_one(model_name, state_path, model_cls):
    df = pd.read_csv(DATA)
    X, y_h, y_p, splits, _ = make_windows(df, LOOKBACK, HORIZON, feature_group=FEATURE_GROUP)
    train_idx = splits == 0
    test_idx = splits == 2
    X_train, X_test = X[train_idx], X[test_idx]
    y_h_test, y_p_test = y_h[test_idx], y_p[test_idx]

    X_train, X_test, _, mean, std = standardize_features(X_train, X_test, X_test)
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_test, dtype=torch.float32),
            torch.tensor(y_h_test, dtype=torch.float32),
            torch.tensor(y_p_test, dtype=torch.float32),
        ),
        batch_size=256,
        shuffle=False,
    )

    model = model_cls(input_dim=X_test.shape[-1], horizon=HORIZON).to(DEVICE)
    state = torch.load(state_path, map_location=DEVICE)
    model.load_state_dict(state, strict=False)

    mae_h, mae_p, rmse_h, rmse_p, loss_h, loss_p = eval_step(model, test_loader)
    steps = [f"t+{i+1}" for i in range(HORIZON)] + ["mean"]
    out = pd.DataFrame({
        "step": steps,
        "mae_H": list(mae_h) + [mae_h.mean()],
        "mae_P": list(mae_p) + [mae_p.mean()],
        "rmse_H": list(rmse_h) + [rmse_h.mean()],
        "rmse_P": list(rmse_p) + [rmse_p.mean()],
        "loss_H": list(loss_h) + [loss_h.mean()],
        "loss_P": list(loss_p) + [loss_p.mean()],
    })
    out_path = os.path.join("processed", f"step_eval_{model_name}.csv")
    out.to_csv(out_path, index=False)
    print(f"{model_name} -> {out_path}")


if __name__ == "__main__":
    run_one("lstm", "lstm_best.pt", LSTMForecast)
    run_one("transformer", "transformer_best.pt", TransformerForecast)
