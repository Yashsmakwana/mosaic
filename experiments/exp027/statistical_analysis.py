"""MOSAIC Experiment 027 — Standalone Statistical Analysis Verification Script.

Reproduces all paired bootstrap confidence intervals and McNemar significance tests
directly from raw_results.jsonl without model invocation.
"""

import json
import math
from pathlib import Path
import numpy as np


def paired_bootstrap_ci(diffs, num_bootstrap=10000, ci_level=0.95, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.array(diffs, dtype=np.float64)
    n = len(arr)
    mean_obs = float(np.mean(arr))
    boot_means = np.mean(rng.choice(arr, size=(num_bootstrap, n), replace=True), axis=1)
    alpha = 1.0 - ci_level
    low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return mean_obs, low, high


def mcnemar_test(pairs):
    b = sum(1 for t, base in pairs if t == 1 and base == 0)
    c = sum(1 for t, base in pairs if t == 0 and base == 1)
    tot = b + c
    if tot == 0:
        return {"b": 0, "c": 0, "chi2": 0.0, "p_value": 1.0}
    z = (abs(b - c) - 1.0) / math.sqrt(tot)
    chi2 = z ** 2
    p_val = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    return {"b": b, "c": c, "chi2": round(chi2, 4), "p_value": round(p_val, 5)}


def main():
    raw_path = Path("experiments/exp027/raw_results.jsonl")
    records = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    benchmarks = ["sealed_test", "calibrated_historical"]
    for bench in benchmarks:
        print(f"\n=================== {bench.upper()} STATISTICAL AUDIT ===================")
        bench_recs = [r for r in records if r["benchmark"] == bench]
        by_cond = {}
        for r in bench_recs:
            by_cond.setdefault(r["condition_id"], []).append(r)

        base_s3 = [1 if r["is_sound"] else 0 for r in by_cond["C0_S3"]]
        base_s0 = [1 if r["is_sound"] else 0 for r in by_cond["C0_S0"]]

        for cid in ["C1_S3", "C2_S3", "C3_S3", "C4_S3", "C5_Oracle"]:
            treat = [1 if r["is_sound"] else 0 for r in by_cond[cid]]
            sound_pct = sum(treat) / len(treat) * 100.0

            diffs = [t - b for t, b in zip(treat, base_s3)]
            mean_d, low_d, high_d = paired_bootstrap_ci(diffs)
            mcn = mcnemar_test(list(zip(treat, base_s3)))

            print(f"Condition {cid}: Sound={sound_pct:.2f}% | Delta vs C0_S3={mean_d*100.0:+.2f}% [95% CI: {low_d*100.0:+.2f}%, {high_d*100.0:+.2f}%], McNemar p={mcn['p_value']}")


if __name__ == "__main__":
    main()
