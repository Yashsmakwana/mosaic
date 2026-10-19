"""MOSAIC EXP-029 Track A — Frozen Benchmark Reproduction.

Reproduces and certifies the baseline metrics on both the Sealed Test (N=300)
and Historical Benchmark (N=300) from EXP-028 / EXP-027 using the frozen MOSAIC v1.0.0 model.
Outputs results to experiments/exp029/track_a_reproduction.json.
"""

import json
from pathlib import Path
import time
import chess
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)


def run_track_a():
    print("Executing EXP-029 Track A: Frozen Benchmark Reproduction...")
    exp027_dir = Path("experiments/exp027")
    impl_manifest_path = exp027_dir / "implementation_manifest.json"
    ckpt_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    manifest_pool_path = Path("experiments/exp026/candidate_pool_manifest.jsonl")

    with open(impl_manifest_path, "r", encoding="utf-8") as f:
        impl_cfg = json.load(f)["frozen_selector_parameters"]

    device = torch.device("cpu")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
        ckpt_path, SoftMoEMosaicModel, device=device
    )

    s1_ranker = StaticHeuristicRanker(**impl_cfg["S1_StaticHeuristic"])
    s2_ranker = ImprovedLearnedRanker(evaluator=evaluator, **impl_cfg["S2_ImprovedLearned"])
    s3_selector = ConfidenceAwareRanker(
        learned_ranker=s2_ranker,
        heuristic_ranker=s1_ranker,
        **impl_cfg["S3_ConfidenceAware"],
    )

    positions = []
    with open(manifest_pool_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                positions.append(json.loads(line))

    benchmarks_to_eval = ["sealed_test", "calibrated_historical"]
    results = {}

    for b_name in benchmarks_to_eval:
        bench_records = [r for r in positions if r.get("benchmark") == b_name]
        print(f"\nEvaluating {b_name} ({len(bench_records)} positions)...")
        t0 = time.perf_counter()
        sound_count = 0
        mate_blunders = 0
        exact_best_matches = 0
        cpls = []
        latencies = []

        for rec in bench_records:
            fen = rec["fen"]
            ref_best = rec["reference_best_uci"]
            cand_cpls = rec["candidate_cpls"]
            cands = rec["candidate_moves"]

            board = chess.Board(fen)

            t_move_0 = time.perf_counter()
            selection_res = s3_selector.select(board, cands)
            t_move_1 = time.perf_counter()
            latencies.append((t_move_1 - t_move_0) * 1000.0)

            sel_uci = selection_res.selected_move_uci
            if sel_uci == ref_best:
                cpl = 0.0
            else:
                cpl = float(cand_cpls.get(sel_uci, 10000.0))

            cpls.append(cpl)

            if cpl <= 25.0:
                sound_count += 1
            if cpl >= 1000.0:
                mate_blunders += 1
            if sel_uci == ref_best:
                exact_best_matches += 1

        elapsed = time.perf_counter() - t0
        n = len(bench_records)
        results[b_name] = {
            "n": n,
            "sound_moves": sound_count,
            "sound_move_rate": round(sound_count / n * 100.0, 2),
            "median_cpl": float(np.median(cpls)),
            "mean_cpl": float(np.mean(cpls)),
            "mate_blunders": mate_blunders,
            "mate_blunder_rate": round(mate_blunders / n * 100.0, 2),
            "exact_best_matches": exact_best_matches,
            "exact_best_rate": round(exact_best_matches / n * 100.0, 2),
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            "elapsed_seconds": round(elapsed, 2)
        }
        print(f"Results for {b_name}:")
        print(f" - Sound Move Rate: {results[b_name]['sound_move_rate']}% ({sound_count}/{n})")
        print(f" - Median CPL: {results[b_name]['median_cpl']} cp")
        print(f" - Mate Blunder Rate: {results[b_name]['mate_blunder_rate']}% ({mate_blunders}/{n})")
        print(f" - Mean Latency: {results[b_name]['mean_latency_ms']} ms")

    out_file = Path("experiments/exp029/track_a_reproduction.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nTrack A certified reproduction saved to {out_file}")


if __name__ == "__main__":
    run_track_a()
