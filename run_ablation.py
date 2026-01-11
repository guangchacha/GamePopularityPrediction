"""
消融实验批量运行：自动切换特征组并汇总指标。
"""
import os
import re
import csv
import time
import subprocess
from datetime import datetime

GROUPS = ["h_only", "h_sent", "full_no_topic"]
MODELS = [
    ("lstm", "train_lstm.py"),
    ("transformer", "train_transformer.py"),
]

OUT_CSV = os.path.join("processed", "ablation_results.csv")
LOG_DIR = os.path.join("processed", "ablation_logs")


def parse_test_metrics(output: str):
    # 解析: test: loss=... mae_h=... mae_p=...
    m = re.search(r"test:\s+loss=([0-9.]+)\s+mae_h=([0-9.]+)\s+mae_p=([0-9.]+)", output)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def run_one(model_name, script_name, feature_group):
    env = os.environ.copy()
    env["FEATURE_GROUP"] = feature_group
    start = time.time()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] start {model_name} group={feature_group}")
    proc = subprocess.run(
        ["python", script_name],
        capture_output=True,
        text=True,
        env=env
    )
    elapsed = (time.time() - start) / 60.0
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{model_name}_{feature_group}.log")
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(output)
    metrics = parse_test_metrics(output)
    status = "ok" if proc.returncode == 0 and metrics else "fail"
    if status != "ok":
        print(f"[{ts}] fail {model_name} group={feature_group}")
        print(output[-2000:])
        return {
            "timestamp": ts,
            "model": model_name,
            "feature_group": feature_group,
            "status": status,
            "log_path": log_path,
            "test_loss": "",
            "test_mae_h": "",
            "test_mae_p": "",
            "elapsed_min": f"{elapsed:.2f}",
        }

    test_loss, test_mae_h, test_mae_p = metrics
    print(f"[{ts}] done {model_name} group={feature_group} loss={test_loss:.4f} mae_h={test_mae_h:.4f} mae_p={test_mae_p:.4f} elapsed={elapsed:.2f}min")
    return {
        "timestamp": ts,
        "model": model_name,
        "feature_group": feature_group,
        "status": status,
        "log_path": log_path,
        "test_loss": f"{test_loss:.6f}",
        "test_mae_h": f"{test_mae_h:.6f}",
        "test_mae_p": f"{test_mae_p:.6f}",
        "elapsed_min": f"{elapsed:.2f}",
    }


def main():
    os.makedirs("processed", exist_ok=True)
    results = []
    total = len(GROUPS) * len(MODELS)
    done = 0

    for feature_group in GROUPS:
        for model_name, script in MODELS:
            done += 1
            print(f"progress: {done}/{total}")
            results.append(run_one(model_name, script, feature_group))

    # 写入 CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp", "model", "feature_group", "status",
                "test_loss", "test_mae_h", "test_mae_p", "elapsed_min", "log_path"
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"output: {OUT_CSV}")


if __name__ == "__main__":
    main()
