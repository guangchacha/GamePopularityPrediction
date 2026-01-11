"""
衰退分类消融：批量运行 LSTM/Transformer + 特征组，汇总指标与预警列表。
"""
import os
import re
import csv
import time
import subprocess
from datetime import datetime

GROUPS = ["h_only", "h_sent", "full_no_topic"]
MODELS = ["lstm", "transformer"]

OUT_CSV = os.path.join("processed", "decline_ablation_results.csv")
LOG_DIR = os.path.join("processed", "decline_ablation_logs")


def parse_test_metrics(output: str):
    # test: loss=... acc=... prec=... rec=... f1=... auc=...
    m = re.search(
        r"test:\s+loss=([0-9.]+)\s+acc=([0-9.]+)\s+prec=([0-9.]+)\s+rec=([0-9.]+)\s+f1=([0-9.]+)\s+auc=([0-9.]+|nan)",
        output
    )
    if not m:
        return None
    return tuple(float(m.group(i)) for i in range(1, 7))


def run_one(model_type, feature_group):
    env = os.environ.copy()
    env["MODEL_TYPE"] = model_type
    env["FEATURE_GROUP"] = feature_group
    start = time.time()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] start {model_type} group={feature_group}")
    proc = subprocess.run(
        ["python", "train_decline.py"],
        capture_output=True,
        text=True,
        env=env
    )
    elapsed = (time.time() - start) / 60.0
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{model_type}_{feature_group}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(output)
    metrics = parse_test_metrics(output)
    status = "ok" if proc.returncode == 0 and metrics else "fail"
    if status != "ok":
        print(f"[{ts}] fail {model_type} group={feature_group}")
        print(output[-2000:])
        return {
            "timestamp": ts,
            "model": model_type,
            "feature_group": feature_group,
            "status": status,
            "log_path": log_path,
            "test_loss": "",
            "acc": "",
            "prec": "",
            "rec": "",
            "f1": "",
            "auc": "",
            "elapsed_min": f"{elapsed:.2f}",
        }

    test_loss, acc, prec, rec, f1, auc = metrics
    print(
        f"[{ts}] done {model_type} group={feature_group} "
        f"loss={test_loss:.4f} f1={f1:.4f} auc={auc:.4f} elapsed={elapsed:.2f}min"
    )
    return {
        "timestamp": ts,
        "model": model_type,
        "feature_group": feature_group,
        "status": status,
        "test_loss": f"{test_loss:.6f}",
        "acc": f"{acc:.6f}",
        "prec": f"{prec:.6f}",
        "rec": f"{rec:.6f}",
        "f1": f"{f1:.6f}",
        "auc": f"{auc:.6f}",
        "elapsed_min": f"{elapsed:.2f}",
    }


def main():
    os.makedirs("processed", exist_ok=True)
    results = []
    total = len(GROUPS) * len(MODELS)
    done = 0

    for feature_group in GROUPS:
        for model_type in MODELS:
            done += 1
            print(f"progress: {done}/{total}")
            results.append(run_one(model_type, feature_group))

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp", "model", "feature_group", "status",
                "test_loss", "acc", "prec", "rec", "f1", "auc", "elapsed_min", "log_path"
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"output: {OUT_CSV}")


if __name__ == "__main__":
    main()
