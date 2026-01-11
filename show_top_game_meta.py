"""
查询评论周数最多的游戏元数据，并打印到终端。
"""
import os
import pandas as pd

WEEKLY_PATH = os.path.join("processed", "dataset_weekly_with_features.csv")
META_PATH = os.path.join("processed", "games_meta_filtered.csv")


def main():
    weekly = pd.read_csv(WEEKLY_PATH)
    meta = pd.read_csv(META_PATH)

    top_app = weekly["app_id"].value_counts().idxmax()
    print(f"评论周数最多的 app_id: {top_app}")

    row = meta[meta["app_id"] == top_app]
    if row.empty:
        print("元数据中未找到该 app_id")
        return

    pd.set_option("display.max_columns", None)
    print("元数据：")
    print(row.head(1).T)


if __name__ == "__main__":
    main()
