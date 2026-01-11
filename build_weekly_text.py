"""
按 app_id + 周聚合评论文本，输出分文件周级文本表。
"""
import os
import time
import pandas as pd
import numpy as np

PROCESSED_DIR = "processed"
REVIEW_DIR = "Game Reviews"
OUTPUT_DIR = os.path.join(PROCESSED_DIR, "reviews_weekly_text_by_app")

KEEP_IDS_PATH = os.path.join(PROCESSED_DIR, "keep_app_ids.csv")
PROGRESS_EVERY = 200
TEXT_SEPARATOR = " ||| "


def parse_date(x):
    try:
        if str(x).isdigit():
            return pd.to_datetime(int(x), unit="s")
        return pd.to_datetime(x, errors="coerce")
    except:
        return pd.NaT


def main():
    keep_ids = set(pd.read_csv(KEEP_IDS_PATH)["app_id"].astype(int).tolist())
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_files = [f for f in os.listdir(REVIEW_DIR) if f.endswith(".csv")]
    files = []
    for fname in all_files:
        try:
            app_id = int(fname.split("_")[0])
        except:
            continue
        if app_id in keep_ids:
            files.append(fname)

    total = len(files)
    start = time.time()
    wrote_header = set()

    for i, fname in enumerate(sorted(files), 1):
        app_id = int(fname.split("_")[0])

        path = os.path.join(REVIEW_DIR, fname)
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except:
            df = pd.read_csv(path, encoding="latin1")

        df["app_id"] = app_id

        if "review" not in df.columns or "post_date" not in df.columns:
            continue

        df["review_date"] = df["post_date"].apply(parse_date)
        df = df.rename(columns={"review": "review_text"})
        df["review_text"] = df["review_text"].fillna("").astype(str)

        df["year_week"] = df["review_date"].dt.to_period("W").astype(str)
        df = df[df["year_week"].notna()]

        if df.empty:
            continue

        grouped = df.groupby(["app_id", "year_week"])["review_text"].apply(
            lambda x: TEXT_SEPARATOR.join([t for t in x if t])
        ).reset_index()

        grouped["week_start"] = pd.to_datetime(
            grouped["year_week"].astype(str).str.split("/").str[0],
            errors="coerce"
        )

        out_path = os.path.join(OUTPUT_DIR, f"app_id={app_id}.csv")
        write_header = app_id not in wrote_header
        grouped.to_csv(out_path, mode="w" if write_header else "a", header=write_header, index=False)
        wrote_header.add(app_id)

        if i % PROGRESS_EVERY == 0 or i == total:
            elapsed = time.time() - start
            pct = (i / total) * 100 if total else 0
            print(f"[{i}/{total}] {pct:.1f}% elapsed={elapsed/60:.1f} min")

    print(f"output_dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
