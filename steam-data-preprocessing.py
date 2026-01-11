"""
数据预处理：读取元数据和原始评论，生成周级统计与对齐结果。
"""
import json
import time
import pandas as pd
import numpy as np
import os

# games.json
with open("games.json", "r", encoding="utf-8") as f:
    raw_meta = json.load(f)

def safe_list(x):
    return x if isinstance(x, list) else []

meta_rows = []
genre_flags = ["Indie", "Action", "Adventure", "Strategy", "RPG", "Simulation"]
for app_id, item in raw_meta.items():
    app_id_int = int(app_id)
    genres = safe_list(item.get("genres"))
    categories = safe_list(item.get("categories"))
    tags = item.get("tags") if isinstance(item.get("tags"), dict) else {}
    price = item.get("price")
    try:
        price_val = float(price) if price is not None and price != "" else 0.0
    except:
        price_val = 0.0

    row = {
        "app_id": app_id_int,
        "name": item.get("name"),
        "release_date": pd.to_datetime(item.get("release_date"), errors="coerce"),
        "required_age": item.get("required_age"),
        "price": price_val,
        "is_free": 1 if price_val == 0 else 0,
        "is_early_access": 1 if "Early Access" in categories else 0,
        "language_count": len(safe_list(item.get("supported_languages"))),
        "full_audio_language_count": len(safe_list(item.get("full_audio_languages"))),
        "category_count": len(categories),
        "genre_count": len(genres),
        "tag_count": len(tags),
        "positive": item.get("positive"),
        "negative": item.get("negative"),
        "estimated_owners": item.get("estimated_owners"),
        "average_playtime_forever": item.get("average_playtime_forever"),
        "average_playtime_2weeks": item.get("average_playtime_2weeks"),
        "median_playtime_forever": item.get("median_playtime_forever"),
        "median_playtime_2weeks": item.get("median_playtime_2weeks"),
        "peak_ccu": item.get("peak_ccu")
    }
    for g in genre_flags:
        row[f"GenreIs{g}"] = 1 if g in genres else 0
    meta_rows.append(row)

meta_clean = pd.DataFrame(meta_rows).drop_duplicates(subset=["app_id"])
os.makedirs("processed", exist_ok=True)
meta_clean.to_csv("processed/games_meta_clean.csv", index=False)

review_dir = "Game Reviews"
os.makedirs("processed", exist_ok=True)

SAVE_RAW_LONG = False
RAW_LONG_PATH = "processed/reviews_raw_long.csv"
raw_write_header = True

weekly_acc = {}
app_acc = {}

def parse_date(x):
    try:
        if str(x).isdigit():
            return pd.to_datetime(int(x), unit="s")
        return pd.to_datetime(x, errors="coerce")
    except:
        return pd.NaT

def normalize_recommend(x):
    if pd.isna(x):
        return 0
    if isinstance(x, str):
        v = x.strip().lower()
        if v in ["recommended", "yes", "true", "1"]:
            return 1
        if v in ["not recommended", "no", "false", "0"]:
            return 0
        return 0
    return 1 if x is True else 0

review_files = [f for f in os.listdir(review_dir) if f.endswith(".csv")]
total_files = len(review_files)
start_time = time.time()
progress_every = 200

for i, fname in enumerate(sorted(review_files), 1):
    if not fname.endswith(".csv"):
        continue

    app_id = int(fname.split("_")[0])
    path = os.path.join(review_dir, fname)

    # encoding fallback
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except:
        df = pd.read_csv(path, encoding="latin1")

    df["app_id"] = app_id

    if "review" not in df.columns:
        df["review"] = np.nan
    if "post_date" not in df.columns:
        df["post_date"] = np.nan
    if "recommend" not in df.columns:
        df["recommend"] = np.nan
    if "playtime" not in df.columns:
        df["playtime"] = np.nan
    if "helpfulness" not in df.columns:
        df["helpfulness"] = np.nan

    # date parsing
    df["review_date"] = df["post_date"].apply(parse_date)

    # normalize recommend to 0/1
    df["recommend"] = df["recommend"].apply(normalize_recommend).astype(int)

    # numeric playtime
    df["playtime"] = pd.to_numeric(df["playtime"], errors="coerce")

    df = df.rename(columns={"review": "review_text"})

    # optional: write raw long incrementally (very large)
    if SAVE_RAW_LONG:
        df.to_csv(RAW_LONG_PATH, mode="w" if raw_write_header else "a", header=raw_write_header, index=False)
        raw_write_header = False

    # streaming weekly aggregation
    df["year_week"] = df["review_date"].dt.to_period("W").astype(str)
    agg = df.groupby(["app_id", "year_week"]).agg(
        review_count=("recommend", "count"),
        positive_sum=("recommend", "sum"),
        playtime_sum=("playtime", "sum"),
        playtime_count=("playtime", "count"),
        helpful_sum=("helpfulness", "sum"),
        helpful_count=("helpfulness", "count")
    ).reset_index()

    for _, row in agg.iterrows():
        key = (int(row["app_id"]), row["year_week"])
        if key not in weekly_acc:
            weekly_acc[key] = {
                "review_count": 0,
                "positive_sum": 0.0,
                "playtime_sum": 0.0,
                "playtime_count": 0,
                "helpful_sum": 0.0,
                "helpful_count": 0
            }
        acc = weekly_acc[key]
        acc["review_count"] += int(row["review_count"])
        acc["positive_sum"] += float(row["positive_sum"])
        acc["playtime_sum"] += float(row["playtime_sum"]) if pd.notna(row["playtime_sum"]) else 0.0
        acc["playtime_count"] += int(row["playtime_count"])
        acc["helpful_sum"] += float(row["helpful_sum"]) if pd.notna(row["helpful_sum"]) else 0.0
        acc["helpful_count"] += int(row["helpful_count"])

    # app-level stats for filtering
    app_key = int(app_id)
    if app_key not in app_acc:
        app_acc[app_key] = {
            "review_count": 0,
            "positive_sum": 0.0,
            "playtime_sum": 0.0,
            "playtime_count": 0,
            "helpful_sum": 0.0,
            "helpful_count": 0,
            "first_review_date": None,
            "last_review_date": None
        }
    acc_app = app_acc[app_key]
    acc_app["review_count"] += int(df["recommend"].count())
    acc_app["positive_sum"] += float(df["recommend"].sum())
    acc_app["playtime_sum"] += float(df["playtime"].sum(skipna=True))
    acc_app["playtime_count"] += int(df["playtime"].count())
    acc_app["helpful_sum"] += float(df["helpfulness"].sum(skipna=True))
    acc_app["helpful_count"] += int(df["helpfulness"].count())
    if df["review_date"].notna().any():
        min_dt = df["review_date"].min()
        max_dt = df["review_date"].max()
        acc_app["first_review_date"] = min_dt if acc_app["first_review_date"] is None else min(acc_app["first_review_date"], min_dt)
        acc_app["last_review_date"] = max_dt if acc_app["last_review_date"] is None else max(acc_app["last_review_date"], max_dt)

    if i % progress_every == 0 or i == total_files:
        elapsed = time.time() - start_time
        pct = (i / total_files) * 100 if total_files else 0
        print(f"[{i}/{total_files}] {pct:.1f}% elapsed={elapsed/60:.1f} min")

# weekly output
weekly_rows = []
for (app_id, year_week), acc in weekly_acc.items():
    rc = acc["review_count"]
    ptc = acc["playtime_count"]
    hpc = acc["helpful_count"]
    weekly_rows.append({
        "app_id": app_id,
        "year_week": year_week,
        "review_count": rc,
        "positive_ratio": acc["positive_sum"] / rc if rc else 0,
        "avg_playtime": acc["playtime_sum"] / ptc if ptc else 0,
        "avg_helpful": acc["helpful_sum"] / hpc if hpc else 0
    })

weekly = pd.DataFrame(weekly_rows)
weekly.to_csv("processed/reviews_weekly_agg.csv", index=False)

# app stats output
app_rows = []
for app_id, acc in app_acc.items():
    ptc = acc["playtime_count"]
    hpc = acc["helpful_count"]
    rc = acc["review_count"]
    app_rows.append({
        "app_id": app_id,
        "review_count": rc,
        "positive_ratio": acc["positive_sum"] / rc if rc else 0,
        "avg_playtime": acc["playtime_sum"] / ptc if ptc else 0,
        "avg_helpful": acc["helpful_sum"] / hpc if hpc else 0,
        "first_review_date": acc["first_review_date"],
        "last_review_date": acc["last_review_date"]
    })
app_stats = pd.DataFrame(app_rows)
app_stats.to_csv("processed/reviews_app_stats.csv", index=False)

meta = meta_clean

valid_ids = set(meta["app_id"]) & set(weekly["app_id"])

meta = meta[meta["app_id"].isin(valid_ids)]
weekly = weekly[weekly["app_id"].isin(valid_ids)]

missing_meta = set(weekly["app_id"]) - set(meta["app_id"])
missing_reviews = set(meta["app_id"]) - set(weekly["app_id"])

pd.DataFrame({"missing_in_meta": list(missing_meta)}).to_csv(
    "processed/id_missing_in_meta.csv", index=False
)
pd.DataFrame({"missing_in_reviews": list(missing_reviews)}).to_csv(
    "processed/id_missing_in_reviews.csv", index=False
)

meta.to_csv("processed/games_meta_clean.csv", index=False)
weekly.to_csv("processed/reviews_weekly_agg.csv", index=False)
