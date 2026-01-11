"""
Attention 热力图：基于已训练的 Transformer（full_no_topic）对“评论周数最多的游戏”绘制注意力热图。
输出：processed/figures/attention_heatmap.png
"""
import os
import math
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt

from ts_dataset import build_feature_columns, make_windows, standardize_features

DATA_PATH = os.path.join("processed", "dataset_weekly_with_features.csv")
MODEL_PATH = "transformer_best.pt"
OUT_DIR = os.path.join("processed", "figures")
OUT_PATH = os.path.join(OUT_DIR, "attention_heatmap.png")

LOOKBACK = 12
HORIZON = 4
FEATURE_GROUP = "full_no_topic"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def setup_plot_style():
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False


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


class AttnEncoderLayer(nn.Module):
    def __init__(self, d_model=128, nhead=4, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * 4, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(self, x):
        attn_out, attn_weights = self.self_attn(x, x, x, need_weights=True, average_attn_weights=False)
        x = self.norm1(x + self.dropout1(attn_out))
        ff = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = self.norm2(x + self.dropout2(ff))
        return x, attn_weights


class TransformerWithAttn(nn.Module):
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2, dropout=0.1, horizon=4):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        self.pos = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([AttnEncoderLayer(d_model, nhead, dropout) for _ in range(num_layers)])
        self.head_h = nn.Linear(d_model, horizon)
        self.head_p = nn.Linear(d_model, horizon)

    def forward(self, x):
        x = self.proj(x)
        x = self.pos(x)
        last_attn = None
        for layer in self.layers:
            x, attn = layer(x)
            last_attn = attn
        last = x[:, -1, :]
        return self.head_h(last), self.head_p(last), last_attn


def main():
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_plot_style()

    print("读取数据...")
    df = pd.read_csv(DATA_PATH)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")

    # 选择评论周数最多的游戏
    app_id = int(df.groupby("app_id").size().sort_values(ascending=False).index[0])
    g = df[df["app_id"] == app_id].sort_values("week_start")
    feature_cols = build_feature_columns(df, feature_group=FEATURE_GROUP)
    feats = g[feature_cols].to_numpy(dtype=float)
    dates = g["week_start"].to_list()

    if len(feats) < LOOKBACK:
        raise SystemExit("样本长度不足，无法绘制注意力。")

    # 选择最后一个窗口
    x = feats[-LOOKBACK:]
    # 标准化：用训练统计，近似采用整体均值/方差
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    x = (x - mean) / std
    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    print("加载模型...")
    model = TransformerWithAttn(input_dim=x.shape[-1], horizon=HORIZON).to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state, strict=False)
    model.eval()

    with torch.no_grad():
        _, _, attn = model(x)

    # attn: [batch, heads, tgt, src] -> 平均头
    attn = attn.mean(dim=1).squeeze(0).cpu().numpy()

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(attn, cmap="viridis", aspect="auto")
    ax.set_title(f"注意力热力图（app_id={app_id}）")
    ax.set_xlabel("历史周")
    ax.set_ylabel("历史周")
    ticks = list(range(len(dates[-LOOKBACK:])))
    labels = [d.strftime("%Y-%m-%d") for d in dates[-LOOKBACK:]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"输出: {OUT_PATH}")
    print(f"耗时: {(time.time() - start)/60:.1f} min")


if __name__ == "__main__":
    main()
