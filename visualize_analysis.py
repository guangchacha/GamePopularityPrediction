"""
可解释性可视化：生成热度/口碑曲线、情绪趋势图（已取消主题）。
图片输出到 processed/figures，中文标注。
"""
import os
import time
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = os.path.join("processed", "dataset_weekly_with_features.csv")
OUT_DIR = os.path.join("processed", "figures")

MAX_WEEKS = 200  # 防止过长序列导致图过密


def setup_plot_style():
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False


def pick_app_id(df: pd.DataFrame):
    counts = df.groupby("app_id").size().sort_values(ascending=False)
    return int(counts.index[0])


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_plot_style()

    print("读取数据...")
    df = pd.read_csv(DATA_PATH)
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")

    app_id = pick_app_id(df)
    print(f"选择样本 app_id={app_id}")

    g = df[df["app_id"] == app_id].sort_values("week_start").copy()
    if len(g) > MAX_WEEKS:
        g = g.iloc[-MAX_WEEKS:]

    # 1) 热度/口碑曲线
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(g["week_start"], g["H_t"], color="#1f77b4", label="热度 H_t")
    ax1.set_ylabel("热度（对数评论量）")
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(g["week_start"], g["P_t"], color="#d62728", label="口碑 P_t")
    ax2.set_ylabel("口碑（好评比例）")

    ax1.set_title("热度与口碑趋势（周）")
    fig.legend(loc="upper right")
    save_fig(fig, os.path.join(OUT_DIR, "trend_heat_popularity.png"))

    # 2) 情绪趋势图
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g["week_start"], g["sent_mean"], color="#2ca02c", label="情绪均值")
    ax.plot(g["week_start"], g["neg_ratio"], color="#9467bd", label="负向比例")
    ax.set_title("情绪序列趋势（周）")
    ax.set_ylabel("情绪指标")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    save_fig(fig, os.path.join(OUT_DIR, "trend_sentiment.png"))

    print(f"输出目录: {OUT_DIR}")
    print(f"耗时: {(time.time() - start)/60:.1f} min")


if __name__ == "__main__":
    main()
