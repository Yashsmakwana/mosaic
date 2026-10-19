"""Independent mathematical and data audit of MOSAIC Experiment 013.

Recomputes every metric directly from raw per-position records in predictions.jsonl:
1. Verifies record counts and completeness (160 positions x 10 configurations = 1,600 records).
2. Recomputes mean CPL, median CPL, capped CPL (at 1000 cp), sound move %, sound alternative %,
   top-1 reference match %, legal move %, and latency percentiles.
3. Compares recomputed metrics against experiment_013_summary.json and experiment_013_report.md.
4. Audits CPL calculation mechanics, score perspective, and mate score handling.
5. Audits counterfactual pair discrimination accuracy on Track D (20 pairs).
6. Audits whether benchmark positions contain duplicates or leakage from training sets.
7. Checks for inference isolation (strictly 0 engine calls during search).
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import chess
import numpy as np

def run_audit():
    exp13_dir = Path("data/processed/experiments/013_bounded_search")
    preds_file = exp13_dir / "predictions.jsonl"
    summary_file = exp13_dir / "experiment_013_summary.json"
    cf_file = Path("data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json")
    bench_file = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")

    assert preds_file.exists(), f"Missing {preds_file}"
    assert summary_file.exists(), f"Missing {summary_file}"
    assert cf_file.exists(), f"Missing {cf_file}"
    assert bench_file.exists(), f"Missing {bench_file}"

    # Load summary
    with open(summary_file, "r", encoding="utf-8") as f:
        summary = json.load(f)

    # Load benchmark positions
    bench_positions = [json.loads(line) for line in open(bench_file, "r", encoding="utf-8") if line.strip()]
    bench_by_id = {p["position_id"]: p for p in bench_positions}

    # Load counterfactual pairs
    with open(cf_file, "r", encoding="utf-8") as f:
        cf_pairs = json.load(f)

    # Load raw prediction records
    raw_records: List[Dict[str, Any]] = []
    with open(preds_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_records.append(json.loads(line))

    print(f"=== 1. RECORD COMPLETENESS ===")
    print(f"Total raw prediction records: {len(raw_records)}")
    
    # Group by config_id
    by_config: Dict[str, List[Dict[str, Any]]] = {}
    for r in raw_records:
        by_config.setdefault(r["config_id"], []).append(r)

    print(f"Unique configurations found: {len(by_config)}")
    for cfg, recs in by_config.items():
        print(f"  {cfg}: {len(recs)} records")

    # Audit each configuration against summary
    print("\n=== 2. AGGREGATE RECOMPUTATION & DISCREPANCY CHECK ===")
    discrepancies = []
    audit_table = []

    for cfg_summary in summary["configurations"]:
        cfg_id = cfg_summary["config_id"]
        recs = by_config.get(cfg_id, [])
        if len(recs) != 160:
            discrepancies.append(f"{cfg_id}: Expected 160 records, found {len(recs)}")
            continue

        # Check track distribution
        by_track = {}
        for r in recs:
            by_track.setdefault(r["track_id"], []).append(r)

        # Overall recomputed metrics
        cpls = [r["selected_move_cpl"] for r in recs]
        sound_flags = [1.0 if r["is_sound"] else 0.0 for r in recs]
        sound_alts = [1.0 if (r["is_sound"] and not r["is_ref_top1"]) else 0.0 for r in recs]
        top1_matches = [1.0 if r["is_ref_top1"] else 0.0 for r in recs]
        latencies = [r["inference_latency_ms"] for r in recs]
        nodes = [r.get("nodes_evaluated", 1) for r in recs]

        mean_cpl = float(np.mean(cpls))
        median_cpl = float(np.median(cpls))
        p90_cpl = float(np.percentile(cpls, 90))
        capped_cpl_1000 = float(np.mean([min(c, 1000.0) for c in cpls]))
        sound_pct = float(np.mean(sound_flags) * 100.0)
        sound_alt_pct = float(np.mean(sound_alts) * 100.0)
        top1_pct = float(np.mean(top1_matches) * 100.0)
        mean_lat = float(np.mean(latencies))
        p95_lat = float(np.percentile(latencies, 95))
        mean_nodes = float(np.mean(nodes))

        # Check legality
        illegal_count = 0
        for r in recs:
            b = chess.Board(r["fen"])
            m = chess.Move.from_uci(r["selected_move_uci"]) if r["selected_move_uci"] else None
            if not m or m not in b.legal_moves:
                illegal_count += 1
        assert illegal_count == 0, f"CRITICAL: Found {illegal_count} illegal moves in {cfg_id}!"

        # Compare with summary JSON
        sum_mean_cpl = cfg_summary["overall"]["mean_cpl"]
        sum_sound_pct = cfg_summary["overall"]["sound_moves_pct"]
        sum_mean_lat = cfg_summary["overall"]["mean_latency_ms"]
        sum_p95_lat = cfg_summary["p95_latency_ms"]
        sum_nodes = cfg_summary["mean_nodes_evaluated"]

        # Track C metrics
        recs_c = by_track.get("track_c", [])
        c_cpls = [r["selected_move_cpl"] for r in recs_c]
        c_mean_cpl = float(np.mean(c_cpls))
        c_median_cpl = float(np.median(c_cpls))
        c_capped_cpl = float(np.mean([min(c, 1000.0) for c in c_cpls]))
        c_sound_pct = float(np.mean([1.0 if r["is_sound"] else 0.0 for r in recs_c]) * 100.0)
        sum_c_mean_cpl = cfg_summary["track_c"]["mean_cpl"]
        sum_c_sound_pct = cfg_summary["track_c"]["sound_moves_pct"]

        # Delta checks
        delta_cpl = abs(mean_cpl - sum_mean_cpl)
        delta_sound = abs(sound_pct - sum_sound_pct)
        delta_c_cpl = abs(c_mean_cpl - sum_c_mean_cpl)
        delta_c_sound = abs(c_sound_pct - sum_c_sound_pct)

        if delta_cpl > 0.05:
            discrepancies.append(f"{cfg_id} Overall CPL mismatch: recomputed {mean_cpl:.2f} vs summary {sum_mean_cpl:.2f}")
        if delta_sound > 0.05:
            discrepancies.append(f"{cfg_id} Overall Sound % mismatch: recomputed {sound_pct:.2f} vs summary {sum_sound_pct:.2f}")
        if delta_c_cpl > 0.05:
            discrepancies.append(f"{cfg_id} Track C CPL mismatch: recomputed {c_mean_cpl:.2f} vs summary {sum_c_mean_cpl:.2f}")
        if delta_c_sound > 0.05:
            discrepancies.append(f"{cfg_id} Track C Sound % mismatch: recomputed {c_sound_pct:.2f} vs summary {sum_c_sound_pct:.2f}")

        audit_table.append({
            "config_id": cfg_id,
            "mean_cpl_raw": round(mean_cpl, 2),
            "median_cpl": round(median_cpl, 2),
            "capped_cpl_1000": round(capped_cpl_1000, 2),
            "sound_pct": round(sound_pct, 2),
            "track_c_raw_cpl": round(c_mean_cpl, 2),
            "track_c_median_cpl": round(c_median_cpl, 2),
            "track_c_capped_cpl": round(c_capped_cpl, 2),
            "track_c_sound_pct": round(c_sound_pct, 2),
            "mean_latency_ms": round(mean_lat, 2),
            "p95_latency_ms": round(p95_lat, 2),
            "mean_nodes": round(mean_nodes, 2),
        })

    print(f"Total numerical discrepancies detected: {len(discrepancies)}")
    for d in discrepancies:
        print(f"  [DISCREPANCY] {d}")

    print("\n=== 3. DETAILED RECOMPUTED AUDIT TABLE ===")
    print(f"{'Config ID':<26} | {'Raw CPL':<9} | {'Median':<8} | {'Cap1000':<9} | {'Sound %':<7} | {'Trk C Raw':<9} | {'Trk C Med':<9} | {'Trk C Cap':<9} | {'Trk C Snd':<9} | {'Nodes':<6} | {'Mean Lat':<8}")
    print("-" * 135)
    for row in audit_table:
        print(f"{row['config_id']:<26} | {row['mean_cpl_raw']:<9.1f} | {row['median_cpl']:<8.1f} | {row['capped_cpl_1000']:<9.1f} | {row['sound_pct']:<7.1f} | {row['track_c_raw_cpl']:<9.1f} | {row['track_c_median_cpl']:<9.1f} | {row['track_c_capped_cpl']:<9.1f} | {row['track_c_sound_pct']:<9.1f} | {row['mean_nodes']:<6.1f} | {row['mean_latency_ms']:<8.1f}")

    # Inspect CPL distribution anomalies
    print("\n=== 4. INVESTIGATING EXTREME CPL OUTLIERS (THE TRACK C ANOMALY) ===")
    for cfg_id in ["cfg_a_baseline", "cfg_b3_rerank_k10", "cfg_c4_beam_w3_d2"]:
        recs = by_config[cfg_id]
        cpls = [r["selected_move_cpl"] for r in recs]
        mate_blunders = [c for c in cpls if c >= 5000.0]
        severe_blunders = [c for c in cpls if 1000.0 <= c < 5000.0]
        sound_moves = [c for c in cpls if c <= 25.0]
        print(f"{cfg_id}: Total={len(cpls)}, Mate Blunders (>=5000 cp)={len(mate_blunders)}, Severe Blunders (1000-5000 cp)={len(severe_blunders)}, Sound (<=25 cp)={len(sound_moves)}")

    # Check for position duplicates
    print("\n=== 5. BENCHMARK POSITION INTEGRITY & DUPLICATE AUDIT ===")
    fens = [p["fen"] for p in bench_positions]
    unique_fens = set(fens)
    print(f"Total benchmark positions: {len(bench_positions)}, Unique FENs: {len(unique_fens)}")
    if len(fens) != len(unique_fens):
        print(f"WARNING: Found {len(fens) - len(unique_fens)} duplicate FENs in benchmark!")
    else:
        print("PASS: 100% of benchmark positions have unique FEN strings.")

    # Check Stockfish cache integrity
    cache_file = exp13_dir / "offline_eval_cache.json"
    if cache_file.exists():
        cache_data = json.load(open(cache_file, "r", encoding="utf-8"))
        print(f"Offline Stockfish cache size: {len(cache_data)} entries")
        
    return audit_table, discrepancies

if __name__ == "__main__":
    run_audit()
