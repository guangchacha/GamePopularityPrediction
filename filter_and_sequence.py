"""
样本筛选与基础时序生成：过滤 AppID 并输出周级训练表。
"""
import os
import pandas as pd
import numpy as np

# Config
MIN_REVIEW_COUNT = 50
MIN_WEEKS_SPAN = 26
MIN_WEEKS_AVAILABLE = 30
PROCESSED_DIR = "processed"

META_PATH = os.path.join(PROCESSED_DIR, "games_meta_clean.csv")
APP_STATS_PATH = os.path.join(PROCESSED_DIR, "reviews_app_stats.csv")
WEEKLY_PATH = os.path.join(PROCESSED_DIR, "reviews_weekly_agg.csv")

KEEP_IDS_PATH = os.path.join(PROCESSED_DIR, "keep_app_ids.csv")
FILTERED_META_PATH = os.path.join(PROCESSED_DIR, "games_meta_filtered.csv")
DATASET_WEEKLY_PATH = os.path.join(PROCESSED_DIR, "dataset_weekly.csv")


def main():
    # Load app stats and compute span
    app_stats = pd.read_csv(APP_STATS_PATH, parse_dates=["first_review_date", "last_review_date"])
    app_stats["weeks_span"] = (
        (app_stats["last_review_date"] - app_stats["first_review_date"]).dt.days / 7.0
    ).fillna(0)

    keep = app_stats[
        (app_stats["review_count"] >= MIN_REVIEW_COUNT) &
        (app_stats["weeks_span"] >= MIN_WEEKS_SPAN)
    ].copy()

    keep_ids = keep["app_id"].astype(int).unique()

    # Build weekly dataset
    weekly = pd.read_csv(WEEKLY_PATH)
    weekly = weekly[weekly["app_id"].isin(keep_ids)].copy()

    # Extract week start date for sorting
    weekly["week_start"] = pd.to_datetime(
        weekly["year_week"].astype(str).str.split("/").str[0],
        errors="coerce"
    )

    weekly["H_t"] = np.log1p(weekly["review_count"])
    weekly["P_t"] = weekly["positive_ratio"]

    weekly = weekly.sort_values(["app_id", "week_start"])

    # Filter by actual available weeks (avoid sparse timelines)
    week_counts = weekly.groupby("app_id").size()
    keep_ids = week_counts[week_counts >= MIN_WEEKS_AVAILABLE].index.astype(int).values
    weekly = weekly[weekly["app_id"].isin(keep_ids)].copy()

    pd.DataFrame({"app_id": keep_ids}).to_csv(KEEP_IDS_PATH, index=False)

    # Filter meta
    meta = pd.read_csv(META_PATH)
    meta = meta[meta["app_id"].isin(keep_ids)]
    meta.to_csv(FILTERED_META_PATH, index=False)

    keep_cols = [
        "app_id", "year_week", "week_start",
        "review_count", "positive_ratio",
        "avg_playtime", "avg_helpful",
        "H_t", "P_t"
    ]
    weekly[keep_cols].to_csv(DATASET_WEEKLY_PATH, index=False)

    print(f"kept_apps={len(keep_ids)}")
    print(f"output: {KEEP_IDS_PATH}")
    print(f"output: {FILTERED_META_PATH}")
    print(f"output: {DATASET_WEEKLY_PATH}")


if __name__ == "__main__":
    main()
