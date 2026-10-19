"""MOSAIC Experiment 027 — Validation Candidate Checkpoint Selection.

Evaluates trained checkpoints (C0 through C4) strictly on the Validation (N=100)
and Development (N=100) partitions under the frozen S3 Confidence-Aware Ranker.

Selects the best performing checkpoint on Validation (tie-breakers: median CPL, mate blunder rate).
Copies the winning model to experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt.
Generates experiments/exp027/implementation_manifest.json.
Zero access to Sealed Test or Historical benchmarks.
"""

import copy
import hashlib
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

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
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp027.select_candidate")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def evaluate_model_on_records(
    checkpoint_path: Path,
    records: List[Dict[str, Any]],
    impl_cfg: Dict[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
        checkpoint_path, SoftMoEMosaicModel, device=device
    )

    s1_ranker = StaticHeuristicRanker(**impl_cfg["S1_StaticHeuristic"]["parameters"])
    s2_ranker = ImprovedLearnedRanker(
        evaluator=evaluator, **impl_cfg["S2_ImprovedLearned"]["parameters"]
    )
    s3_ranker = ConfidenceAwareRanker(
        learned_ranker=s2_ranker,
        heuristic_ranker=s1_ranker,
        **impl_cfg["S3_ConfidenceAware"]["parameters"],
    )

    sound_count = 0
    exact_count = 0
    blunder_count = 0
    mate_count = 0
    sound_when_cand_sound = 0
    cpls: List[float] = []
    latencies: List[float] = []

    for r in records:
        b = chess.Board(r["fen"])
        cands = r["candidate_moves"]
        ref_best = r["reference_best_uci"]
        cand_cpls = r["candidate_cpls"]
        has_sound_in_pool = r["has_sound_candidate"]

        res = s3_ranker.select(b, cands)
        sel_uci = res.selected_move_uci
        lat_ms = res.latency_ms

        cpl = float(cand_cpls.get(sel_uci, 10000.0))
        if sel_uci == ref_best:
            cpl = 0.0

        is_sound = (cpl <= 25.0)
        is_exact = (sel_uci == ref_best)
        is_blunder = (cpl > 200.0)
        is_mate = (cpl >= 1000.0)

        cpls.append(cpl)
        latencies.append(lat_ms)

        if is_sound:
            sound_count += 1
            if has_sound_in_pool:
                sound_when_cand_sound += 1
        if is_exact:
            exact_count += 1
        if is_blunder:
            blunder_count += 1
        if is_mate:
            mate_count += 1

    n = len(records)
    n_sound_pool = sum(1 for r in records if r["has_sound_candidate"])
    capped_cpls = [min(1000.0, c) for c in cpls]

    return {
        "total_positions": n,
        "sound_moves_pct": round(sound_count / n * 100.0, 2),
        "conditional_sound_pct": round(sound_when_cand_sound / max(1, n_sound_pool) * 100.0, 2),
        "exact_best_pct": round(exact_count / n * 100.0, 2),
        "median_cpl": round(float(np.median(cpls)), 1),
        "capped_cpl": round(float(np.mean(capped_cpls)), 1),
        "blunder_rate_pct": round(blunder_count / n * 100.0, 2),
        "mate_blunder_pct": round(mate_count / n * 100.0, 2),
        "mean_latency_ms": round(float(np.mean(latencies)), 2),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def main():
    setup_logging()
    logger.info("Initializing MOSAIC EXP-027 Candidate Selection Suite...")

    exp027_dir = Path("experiments/exp027")
    exp026_dir = Path("experiments/exp026")
    ckpt_dir = exp027_dir / "checkpoints"

    pool_path = exp026_dir / "candidate_pool_manifest.jsonl"
    impl_cfg_path = exp026_dir / "implementation_manifest.json"

    with open(impl_cfg_path, "r", encoding="utf-8") as f:
        impl_cfg = json.load(f)["frozen_configurations"]

    pool_records = []
    with open(pool_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pool_records.append(json.loads(line))

    dev_records = [r for r in pool_records if r["benchmark"] == "dev"]
    val_records = [r for r in pool_records if r["benchmark"] == "val"]
    logger.info(f"Loaded {len(dev_records)} Dev and {len(val_records)} Val positions.")

    candidates = [
        {
            "id": "C0",
            "name": "Frozen_Baseline_Checkpoint",
            "path": Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt"),
            "loss_type": "None (Frozen Historical)",
        },
        {
            "id": "C1",
            "name": "Retrained_Baseline_T0",
            "path": ckpt_dir / "c1_retrained_baseline.pt",
            "loss_type": "T0: Smooth L1 Value Regression",
        },
        {
            "id": "C2",
            "name": "Contrastive_Auxiliary_T1",
            "path": ckpt_dir / "c2_contrastive_auxiliary.pt",
            "loss_type": "T1: Smooth L1 + Contrastive Margin (gamma=0.25, lambda=0.5)",
        },
        {
            "id": "C3",
            "name": "Confidence_Weighted_Contrastive_T2",
            "path": ckpt_dir / "c3_confidence_weighted.pt",
            "loss_type": "T2: Smooth L1 + Confidence-Weighted Contrastive (gamma=0.25, lambda=0.5)",
        },
        {
            "id": "C4",
            "name": "Combined_MultiObjective_T3",
            "path": ckpt_dir / "c4_combined_multiobj.pt",
            "loss_type": "T3: Multi-Objective (Value + Conf Contrastive + Policy CE)",
        },
    ]

    device = torch.device("cpu")
    results = []

    for cand in candidates:
        logger.info(f"Evaluating {cand['id']}: {cand['name']} on Val and Dev...")
        val_metrics = evaluate_model_on_records(cand["path"], val_records, impl_cfg, device)
        dev_metrics = evaluate_model_on_records(cand["path"], dev_records, impl_cfg, device)

        cand_sha = sha256_file(cand["path"])
        cand_summary = {
            "condition_id": cand["id"],
            "condition_name": cand["name"],
            "loss_type": cand["loss_type"],
            "checkpoint_path": str(cand["path"]).replace("\\", "/"),
            "sha256": cand_sha,
            "val_metrics": val_metrics,
            "dev_metrics": dev_metrics,
        }
        results.append(cand_summary)
        logger.info(
            f"  -> Val: Sound={val_metrics['sound_moves_pct']}%, MedCPL={val_metrics['median_cpl']}, MateBlunder={val_metrics['mate_blunder_pct']}% | "
            f"Dev: Sound={dev_metrics['sound_moves_pct']}%, MedCPL={dev_metrics['median_cpl']}"
        )

    # Candidate selection logic strictly on Val partition
    # Priority 1: Highest Val sound_moves_pct
    # Priority 2: Lowest Val median_cpl
    # Priority 3: Lowest Val mate_blunder_pct
    sorted_candidates = sorted(
        results,
        key=lambda x: (
            -x["val_metrics"]["sound_moves_pct"],
            x["val_metrics"]["median_cpl"],
            x["val_metrics"]["mate_blunder_pct"],
        ),
    )

    winner = sorted_candidates[0]
    logger.info(f"\n=================== WINNING CANDIDATE SELECTED ===================")
    logger.info(f"Winner: {winner['condition_id']} ({winner['condition_name']})")
    logger.info(f"Val Sound: {winner['val_metrics']['sound_moves_pct']}% | Val Med CPL: {winner['val_metrics']['median_cpl']}")

    # Copy and freeze as production candidate
    winner_path = Path(winner["checkpoint_path"])
    production_candidate_path = ckpt_dir / "MOSAIC-v1-candidate-exp027.pt"
    shutil.copyfile(winner_path, production_candidate_path)
    prod_sha = sha256_file(production_candidate_path)
    logger.info(f"Frozen production candidate saved to {production_candidate_path}")
    logger.info(f"Production candidate SHA-256: {prod_sha}")

    # Generate implementation_manifest.json
    impl_manifest = {
        "experiment_id": "EXP-MOSAIC-027",
        "frozen_timestamp": "2026-10-11T17:21:00+05:30",
        "selection_partition": "validation",
        "validation_positions_evaluated": len(val_records),
        "development_positions_evaluated": len(dev_records),
        "sealed_test_leakage_prevented": True,
        "selected_production_candidate": {
            "condition_id": winner["condition_id"],
            "condition_name": winner["condition_name"],
            "loss_type": winner["loss_type"],
            "original_checkpoint": winner["checkpoint_path"],
            "production_checkpoint": str(production_candidate_path).replace("\\", "/"),
            "sha256": prod_sha,
            "val_sound_moves_pct": winner["val_metrics"]["sound_moves_pct"],
            "val_median_cpl": winner["val_metrics"]["median_cpl"],
            "val_mate_blunder_pct": winner["val_metrics"]["mate_blunder_pct"],
            "dev_sound_moves_pct": winner["dev_metrics"]["sound_moves_pct"],
            "dev_median_cpl": winner["dev_metrics"]["median_cpl"],
        },
        "all_evaluated_candidates": results,
        "frozen_selector_parameters": {
            "S3_ConfidenceAware": impl_cfg["S3_ConfidenceAware"]["parameters"],
            "S2_ImprovedLearned": impl_cfg["S2_ImprovedLearned"]["parameters"],
            "S1_StaticHeuristic": impl_cfg["S1_StaticHeuristic"]["parameters"],
        },
    }

    manifest_out = exp027_dir / "implementation_manifest.json"
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(impl_manifest, f, indent=2)
    logger.info(f"Implementation manifest saved to {manifest_out}")


if __name__ == "__main__":
    main()
