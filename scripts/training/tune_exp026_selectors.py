"""MOSAIC Experiment 026 — Selector Tuning on Dev & Val Partitions.

Tuning protocol:
- Tune candidate weighting on Development partition (N = 100)
- Validate and freeze parameters on Validation partition (N = 100)
- ZERO access to Sealed Test partition (N = 300)

Produces:
- experiments/exp026/implementation_manifest.json
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Tuple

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

logger = get_logger("exp026.tuning")


def evaluate_selector_on_records(selector, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    sound_count = 0
    mate_count = 0
    total = len(records)
    cpls: List[float] = []

    for r in records:
        board = chess.Board(r["fen"])
        candidates = r["candidate_moves"]
        res = selector.select(board, candidates)
        sel_uci = res.selected_move_uci

        # Grade
        cpl = r["candidate_cpls"].get(sel_uci, 10000.0)
        cpls.append(cpl)
        if cpl <= 25.0:
            sound_count += 1
        if cpl >= 1000.0:
            mate_count += 1

    return {
        "sound_moves": sound_count,
        "sound_pct": round(sound_count / total * 100.0, 2),
        "mate_blunders": mate_count,
        "mate_pct": round(mate_count / total * 100.0, 2),
        "median_cpl": round(float(np.median(cpls)), 1),
    }


def run_tuning():
    setup_logging()
    logger.info("Initializing EXP-026 Selector Tuning on Dev and Val partitions...")

    exp026_dir = Path("experiments/exp026")
    manifest_path = exp026_dir / "candidate_pool_manifest.jsonl"
    assert manifest_path.exists(), f"Missing candidate pool manifest at {manifest_path}"

    dev_records = []
    val_records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["benchmark"] == "dev":
                dev_records.append(r)
            elif r["benchmark"] == "val":
                val_records.append(r)

    logger.info(f"Loaded {len(dev_records)} Dev records and {len(val_records)} Val records.")

    # Load baseline model
    ckpt_path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    device = torch.device("cpu")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_path, SoftMoEMosaicModel, device=device)

    # 1. Tune S1: Static Heuristic Ranker
    logger.info("--- Tuning S1: Static Heuristic Ranker on Dev ---")
    s1_grid = [
        {"w_capture": 1.0, "w_see": 1.0, "w_defense": 100.0, "w_check": 50.0, "w_center": 20.0},
        {"w_capture": 1.0, "w_see": 2.0, "w_defense": 150.0, "w_check": 80.0, "w_center": 25.0},
        {"w_capture": 1.5, "w_see": 3.0, "w_defense": 200.0, "w_check": 100.0, "w_center": 30.0},
    ]

    best_s1_params = None
    best_s1_score = -1.0
    for p in s1_grid:
        ranker = StaticHeuristicRanker(**p)
        eval_metrics = evaluate_selector_on_records(ranker, dev_records)
        logger.info(f"S1 {p} -> Sound: {eval_metrics['sound_pct']}%, Mate: {eval_metrics['mate_pct']}%")
        if eval_metrics["sound_pct"] > best_s1_score:
            best_s1_score = eval_metrics["sound_pct"]
            best_s1_params = p

    # Confirm on Val
    s1_best = StaticHeuristicRanker(**best_s1_params)
    val_s1 = evaluate_selector_on_records(s1_best, val_records)
    logger.info(f"S1 Best on Val -> Sound: {val_s1['sound_pct']}%, Mate: {val_s1['mate_pct']}%")

    # 2. Tune S2: Improved Learned Ranker
    logger.info("--- Tuning S2: Improved Learned Ranker on Dev ---")
    s2_grid = [
        {"w_neural_val": 1.0, "w_mat_norm": 0.5, "w_policy_prob": 0.5, "w_see_safety": 0.5},
        {"w_neural_val": 1.0, "w_mat_norm": 0.8, "w_policy_prob": 0.3, "w_see_safety": 0.8},
        {"w_neural_val": 0.8, "w_mat_norm": 1.0, "w_policy_prob": 0.4, "w_see_safety": 1.0},
        {"w_neural_val": 1.2, "w_mat_norm": 0.6, "w_policy_prob": 0.6, "w_see_safety": 0.4},
    ]

    best_s2_params = None
    best_s2_score = -1.0
    for p in s2_grid:
        ranker = ImprovedLearnedRanker(evaluator=evaluator, **p)
        eval_metrics = evaluate_selector_on_records(ranker, dev_records)
        logger.info(f"S2 {p} -> Sound: {eval_metrics['sound_pct']}%, Mate: {eval_metrics['mate_pct']}%")
        if eval_metrics["sound_pct"] > best_s2_score:
            best_s2_score = eval_metrics["sound_pct"]
            best_s2_params = p

    # Confirm on Val
    s2_best = ImprovedLearnedRanker(evaluator=evaluator, **best_s2_params)
    val_s2 = evaluate_selector_on_records(s2_best, val_records)
    logger.info(f"S2 Best on Val -> Sound: {val_s2['sound_pct']}%, Mate: {val_s2['mate_pct']}%")

    # 3. Tune S3: Confidence-Aware Ranker
    logger.info("--- Tuning S3: Confidence-Aware Ranker on Dev ---")
    s3_grid = [
        {"dispersion_threshold": 0.20, "margin_threshold": 0.05},
        {"dispersion_threshold": 0.25, "margin_threshold": 0.10},
        {"dispersion_threshold": 0.30, "margin_threshold": 0.15},
    ]

    best_s3_params = None
    best_s3_score = -1.0
    for p in s3_grid:
        ranker = ConfidenceAwareRanker(
            learned_ranker=s2_best,
            heuristic_ranker=s1_best,
            **p,
        )
        eval_metrics = evaluate_selector_on_records(ranker, dev_records)
        logger.info(f"S3 {p} -> Sound: {eval_metrics['sound_pct']}%, Mate: {eval_metrics['mate_pct']}%")
        if eval_metrics["sound_pct"] > best_s3_score:
            best_s3_score = eval_metrics["sound_pct"]
            best_s3_params = p

    # Confirm on Val
    s3_best = ConfidenceAwareRanker(
        learned_ranker=s2_best,
        heuristic_ranker=s1_best,
        **best_s3_params,
    )
    val_s3 = evaluate_selector_on_records(s3_best, val_records)
    logger.info(f"S3 Best on Val -> Sound: {val_s3['sound_pct']}%, Mate: {val_s3['mate_pct']}%")

    # Freeze configurations in implementation manifest
    manifest = {
        "experiment_id": "EXP-MOSAIC-026",
        "frozen_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tuning_partitions": {
            "dev_positions": len(dev_records),
            "val_positions": len(val_records),
            "sealed_test_leakage_prevented": True,
        },
        "frozen_configurations": {
            "S1_StaticHeuristic": {
                "parameters": best_s1_params,
                "dev_sound_pct": best_s1_score,
                "val_sound_pct": val_s1["sound_pct"],
            },
            "S2_ImprovedLearned": {
                "parameters": best_s2_params,
                "dev_sound_pct": best_s2_score,
                "val_sound_pct": val_s2["sound_pct"],
            },
            "S3_ConfidenceAware": {
                "parameters": best_s3_params,
                "dev_sound_pct": best_s3_score,
                "val_sound_pct": val_s3["sound_pct"],
            },
            "S4a_RankingOnly": {
                "base_ranker": "S2_ImprovedLearned",
                "search_depth": 0,
            },
            "S4b_Ranking_FrozenSearch": {
                "base_ranker": "S2_ImprovedLearned",
                "search_depth": 2,
                "beam_width": 3,
                "branch_k": 2,
                "max_nodes": 30,
                "max_q_depth": 4,
            },
            "S4c_Ranking_BoundedMinimax": {
                "base_ranker": "S2_ImprovedLearned",
                "search_depth": 2,
                "beam_width": 3,
                "branch_k": 3,
                "max_nodes": 35,
                "max_q_depth": 4,
            },
        },
    }

    impl_path = exp026_dir / "implementation_manifest.json"
    logger.info(f"Saving frozen implementation manifest to {impl_path}...")
    with open(impl_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info("EXP-026 Selector tuning completed and configurations frozen!")


if __name__ == "__main__":
    run_tuning()
