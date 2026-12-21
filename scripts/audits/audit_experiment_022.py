"""Audit script for MOSAIC Experiment 022 raw predictions and summary reconciliation."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List
import numpy as np


def compute_bootstrap_paired_ci(
    diffs: List[float], n_bootstrap: int = 2000, ci: float = 0.95, seed: int = 42
) -> List[float]:
    rng = np.random.default_rng(seed)
    diffs_arr = np.array(diffs, dtype=np.float64)
    boot_means = [
        float(np.mean(rng.choice(diffs_arr, size=len(diffs_arr), replace=True)))
        for _ in range(n_bootstrap)
    ]
    alpha = (1.0 - ci) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return [round(lower * 100, 2), round(upper * 100, 2)]


def main():
    exp_dir = Path("data/processed/experiments/022_incremental_search")
    preds_file = exp_dir / "predictions_incremental_search.jsonl"
    summary_file = exp_dir / "experiment_022_summary.json"

    with open(summary_file, "r", encoding="utf-8") as f:
        summary_data = json.load(f)

    records: List[Dict[str, Any]] = []
    with open(preds_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    print(f"Total raw records loaded: {len(records)}")

    # Group records by (benchmark_name, config_id)
    grouped: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "historical": {},
        "independent": {},
    }
    for r in records:
        b_name = r.get("benchmark_name", "independent")
        cfg_id = r.get("config_id")
        if b_name not in grouped:
            grouped[b_name] = {}
        if cfg_id not in grouped[b_name]:
            grouped[b_name][cfg_id] = []
        grouped[b_name][cfg_id].append(r)

    audit_results: Dict[str, Any] = {"benchmarks": {}}

    for b_name in ["independent", "historical"]:
        print(f"\n=================== BENCHMARK: {b_name.upper()} ===================")
        audit_results["benchmarks"][b_name] = {}
        cfgs = grouped[b_name]

        # First collect 400 ref for paired comparisons
        ref_records = {r["position_id"]: r for r in cfgs.get("cfg_fixed_400", [])}

        for cfg_id, cfg_records in cfgs.items():
            n = len(cfg_records)
            latencies = [r["latency_ms"] for r in cfg_records]
            nodes = [r["total_nodes"] for r in cfg_records]
            cpls = [r["cpl"] for r in cfg_records]
            capped_cpls = [r["capped_cpl"] for r in cfg_records]
            sounds = [1.0 if r["is_sound"] else 0.0 for r in cfg_records]
            blunders = [1.0 if r["is_blunder"] else 0.0 for r in cfg_records]
            mate_blunders = [1.0 if r["is_mate_blunder"] else 0.0 for r in cfg_records]
            legals = [1.0 if r["is_legal"] else 0.0 for r in cfg_records]

            # Timing decomposition
            prof_forward = [
                r.get("profile_metrics", {}).get("time_neural_forward_ms", 0.0)
                for r in cfg_records
            ]
            prof_qs = [
                r.get("profile_metrics", {}).get("time_quiescence_logic_ms", 0.0)
                for r in cfg_records
            ]
            prof_overhead = [
                r.get("profile_metrics", {}).get("time_search_overhead_ms", 0.0)
                for r in cfg_records
            ]
            repeated_tree_nodes = [
                r.get("profile_metrics", {}).get("repeated_tree_nodes", 0.0)
                for r in cfg_records
            ]
            tier_restarts = [
                r.get("profile_metrics", {}).get("tier_restarts_count", 0.0)
                for r in cfg_records
            ]

            recomputed = {
                "num_positions": n,
                "mean_latency_ms": round(float(np.mean(latencies)), 2),
                "median_latency_ms": round(float(np.median(latencies)), 2),
                "p90_latency_ms": round(float(np.percentile(latencies, 90)), 2),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
                "mean_nodes": round(float(np.mean(nodes)), 2),
                "median_nodes": round(float(np.median(nodes)), 2),
                "median_cpl": round(float(np.median(cpls)), 2),
                "mean_capped_cpl": round(float(np.mean(capped_cpls)), 2),
                "sound_pct": round(float(np.mean(sounds)) * 100, 2),
                "blunder_pct": round(float(np.mean(blunders)) * 100, 2),
                "mate_blunder_pct": round(float(np.mean(mate_blunders)) * 100, 2),
                "legal_pct": round(float(np.mean(legals)) * 100, 2),
                "mean_neural_forward_ms": round(float(np.mean(prof_forward)), 2),
                "mean_quiescence_logic_ms": round(float(np.mean(prof_qs)), 2),
                "mean_overhead_ms": round(float(np.mean(prof_overhead)), 2),
                "mean_repeated_tree_nodes": round(float(np.mean(repeated_tree_nodes)), 2),
                "mean_tier_restarts": round(float(np.mean(tier_restarts)), 2),
            }

            # Paired difference vs cfg_fixed_400
            if ref_records:
                paired_sound_diffs = []
                for r in cfg_records:
                    pid = r["position_id"]
                    if pid in ref_records:
                        ref_sound = 1.0 if ref_records[pid]["is_sound"] else 0.0
                        cfg_sound = 1.0 if r["is_sound"] else 0.0
                        paired_sound_diffs.append(cfg_sound - ref_sound)
                if paired_sound_diffs:
                    ci = compute_bootstrap_paired_ci(paired_sound_diffs)
                    recomputed["paired_vs_400_sound_diff_pct"] = round(
                        float(np.mean(paired_sound_diffs)) * 100, 2
                    )
                    recomputed["paired_vs_400_sound_ci95"] = ci

            audit_results["benchmarks"][b_name][cfg_id] = recomputed

            # Compare against summary JSON
            summary_metrics_key = f"{b_name}_metrics"
            summary_cfg = summary_data.get(summary_metrics_key, {}).get(cfg_id, {})
            diff_report = {}
            for k, v in [
                ("num_positions", recomputed["num_positions"]),
                ("mean_latency_ms", recomputed["mean_latency_ms"]),
                ("median_cpl", recomputed["median_cpl"]),
                ("sound_moves_pct", recomputed["sound_pct"]),
                ("mate_blunder_rate_1000_pct", recomputed["mate_blunder_pct"]),
                ("mean_total_nodes", recomputed["mean_nodes"]),
            ]:
                sum_val = summary_cfg.get(k)
                if sum_val is not None and abs(float(sum_val) - float(v)) > 0.1:
                    diff_report[k] = {"recomputed": v, "summary": sum_val}

            print(
                f"{cfg_id:25s} | N={n:3d} | Lat: {recomputed['mean_latency_ms']:6.2f} ms | "
                f"Nodes: {recomputed['mean_nodes']:6.2f} | Med CPL: {recomputed['median_cpl']:6.1f} | "
                f"Sound: {recomputed['sound_pct']:5.2f}% | MateBlund: {recomputed['mate_blunder_pct']:5.2f}%"
            )
            if "paired_vs_400_sound_ci95" in recomputed:
                print(
                    f"   -> Paired vs 400: Delta Sound = {recomputed['paired_vs_400_sound_diff_pct']:+.2f}%, "
                    f"95% CI = {recomputed['paired_vs_400_sound_ci95']}"
                )
            if diff_report:
                print(f"   [!] DISCREPANCIES WITH SUMMARY: {diff_report}")
            else:
                print("   [OK] Exact match with experiment_022_summary.json")

    # Timing decomposition sum check
    print("\n--- TIMING DECOMPOSITION INTEGRITY CHECK ---")
    decomposition_diffs = []
    for r in records:
        if "profile_metrics" in r:
            pm = r["profile_metrics"]
            lat = r["latency_ms"]
            tot_pm = pm.get("total_measured_latency_ms", lat)
            part_sum = (
                pm.get("time_neural_forward_ms", 0.0)
                + pm.get("time_eval_cache_lookup_ms", 0.0)
                + pm.get("time_move_generation_ms", 0.0)
                + pm.get("time_board_operations_ms", 0.0)
                + pm.get("time_candidate_sorting_ms", 0.0)
                + pm.get("time_quiescence_logic_ms", 0.0)
                + pm.get("time_controller_decision_ms", 0.0)
                + pm.get("time_search_overhead_ms", 0.0)
            )
            decomposition_diffs.append(abs(tot_pm - part_sum))

    mean_decomp_diff = float(np.mean(decomposition_diffs))
    max_decomp_diff = float(np.max(decomposition_diffs))
    print(
        f"Decomposition sum vs total measured latency: mean discrepancy = {mean_decomp_diff:.6f} ms, max = {max_decomp_diff:.6f} ms"
    )

    out_audit = exp_dir / "audit_experiment_022_recomputed.json"
    with open(out_audit, "w", encoding="utf-8") as f:
        json.dump(audit_results, f, indent=2)
    print(f"\nAudit complete. Recomputed metrics written to {out_audit}")


if __name__ == "__main__":
    main()
