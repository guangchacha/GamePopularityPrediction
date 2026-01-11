"""
通用时序工具：窗口构建与特征标准化（无主题，仅情绪/元数据）。
"""
import numpy as np
import pandas as pd


def build_feature_columns(df: pd.DataFrame, feature_group: str = "full_no_topic"):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    drop_cols = {"app_id", "review_count", "positive_ratio", "P_t"}
    numeric_cols = [c for c in numeric_cols if c not in drop_cols]

    sent_cols = [c for c in numeric_cols if c in {"sent_mean", "sent_std", "neg_ratio"}]
    meta_cols = [
        "required_age", "price", "is_free", "is_early_access",
        "language_count", "full_audio_language_count", "category_count",
        "genre_count", "tag_count", "positive", "negative",
        "average_playtime_forever", "average_playtime_2weeks",
        "median_playtime_forever", "median_playtime_2weeks", "peak_ccu",
    ]
    meta_cols += [c for c in numeric_cols if c.startswith("GenreIs")]
    meta_cols = [c for c in meta_cols if c in numeric_cols]

    base = [c for c in ["H_t"] if c in numeric_cols]

    if feature_group == "h_only":
        return base
    if feature_group == "h_sent":
        return base + sent_cols
    if feature_group == "full_no_topic":
        return base + sent_cols + meta_cols

    # fallback
    return base + sent_cols + meta_cols


def make_windows(df: pd.DataFrame, lookback: int, horizon: int, feature_group: str = "full_no_topic"):
    df = df.copy()
    df["week_start"] = pd.to_datetime(df["week_start"], errors="coerce")
    df = df.sort_values(["app_id", "week_start"])

    feature_cols = build_feature_columns(df, feature_group=feature_group)
    X_list, y_h_list, y_p_list = [], [], []
    split_list = []

    for app_id, g in df.groupby("app_id"):
        g = g.sort_values("week_start")
        n = len(g)
        if n < lookback + horizon:
            continue

        train_end = int(n * 0.7)
        val_end = int(n * 0.85)

        feats = g[feature_cols].to_numpy(dtype=float)
        h = g["H_t"].to_numpy(dtype=float)
        p = g["P_t"].to_numpy(dtype=float)

        for i in range(0, n - lookback - horizon + 1):
            target_end = i + lookback + horizon - 1
            if target_end < train_end:
                split = 0
            elif target_end < val_end:
                split = 1
            else:
                split = 2

            X_list.append(feats[i : i + lookback])
            y_h_list.append(h[i + lookback : i + lookback + horizon])
            y_p_list.append(p[i + lookback : i + lookback + horizon])
            split_list.append(split)

    X = np.asarray(X_list, dtype=float)
    y_h = np.asarray(y_h_list, dtype=float)
    y_p = np.asarray(y_p_list, dtype=float)
    splits = np.asarray(split_list, dtype=int)

    return X, y_h, y_p, splits, feature_cols


def standardize_features(X_train, X_val, X_test):
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std == 0] = 1.0

    def _apply(x):
        return (x - mean) / std

    return _apply(X_train), _apply(X_val), _apply(X_test), mean, std
