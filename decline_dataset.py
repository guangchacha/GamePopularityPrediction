"""
衰退分类数据构建：生成滑动窗口与 decline_flag 标签。
"""
import numpy as np
import pandas as pd

from ts_dataset import build_feature_columns, standardize_features


def make_decline_windows(
    df: pd.DataFrame,
    lookback: int,
    horizon: int,
    delta: float,
    feature_group: str = "full_no_topic",
):
    df = df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.sort_values(["app_id", "week_start"])

    feature_cols = build_feature_columns(df, feature_group=feature_group)
    X_list, y_list, split_list = [], [], []
    meta_list = []  # (app_id, week_start)

    for app_id, g in df.groupby("app_id"):
        g = g.sort_values("week_start")
        n = len(g)
        if n < lookback + horizon:
            continue

        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        feats = g[feature_cols].to_numpy(dtype=float)
        h = g["H_t"].to_numpy(dtype=float)
        dates = g["week_start"].to_numpy()

        for i in range(0, n - lookback - horizon + 1):
            t = i + lookback - 1
            if t - horizon + 1 < 0:
                continue
            if t + horizon >= n:
                continue

            past_mean = h[t - horizon + 1 : t + 1].mean()
            future_mean = h[t + 1 : t + horizon + 1].mean()
            label = 1 if future_mean <= past_mean * (1 - delta) else 0

            target_end = t + horizon
            if target_end < train_end:
                split = 0
            elif target_end < val_end:
                split = 1
            else:
                split = 2

            X_list.append(feats[i : i + lookback])
            y_list.append(label)
            split_list.append(split)
            meta_list.append((app_id, dates[t]))

    X = np.asarray(X_list, dtype=float)
    y = np.asarray(y_list, dtype=int)
    splits = np.asarray(split_list, dtype=int)

    return X, y, splits, feature_cols, meta_list
