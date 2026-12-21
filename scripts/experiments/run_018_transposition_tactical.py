#!/usr/bin/env python3
"""CLI driver for MOSAIC Experiment 018:
Transposition-Aware Tactical Search and Neural Distillation.

Executes the full controlled ablation matrix across:
1. Historical Compositional Benchmark (N = 160)
2. Independent Compositional Benchmark (N = 300)
"""

import argparse
import logging
from pathlib import Path
import sys

# Ensure UTF-8 output on Windows console
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

from mosaic.search.experiment_018_runner import Experiment018Config, Experiment018Runner
from mosaic.utils.logging import get_logger

logger = get_logger("scripts.run_018_transposition_tactical")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run MOSAIC Experiment 018: Transposition-Aware Tactical Search and Neural Distillation"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/experiments/018_transposition_tactical"),
        help="Directory to save experiment predictions and summary",
    )
    parser.add_argument(
        "--historical-benchmark",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl"),
        help="Path to historical benchmark positions JSONL",
    )
    parser.add_argument(
        "--historical-counterfactual",
        type=Path,
        default=Path("data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json"),
        help="Path to historical counterfactual pairs JSON",
    )
    parser.add_argument(
        "--independent-benchmark",
        type=Path,
        default=Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl"),
        help="Path to independent benchmark positions JSONL",
    )
    parser.add_argument(
        "--independent-counterfactual",
        type=Path,
        default=Path("data/processed/experiments/017_tactical_generalization/counterfactual_pairs_017.json"),
        help="Path to independent counterfactual pairs JSON",
    )
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt"),
        help="Path to baseline SoftMoE checkpoint",
    )
    parser.add_argument(
        "--distill-policy",
        type=Path,
        default=Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_policy_only.pt"),
        help="Path to distilled policy checkpoint",
    )
    parser.add_argument(
        "--distill-value",
        type=Path,
        default=Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt"),
        help="Path to distilled value checkpoint",
    )
    parser.add_argument(
        "--distill-joint",
        type=Path,
        default=Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_joint.pt"),
        help="Path to distilled joint checkpoint",
    )
    parser.add_argument(
        "--stockfish-path",
        type=Path,
        default=Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe"),
        help="Path to Stockfish binary for offline reference grading",
    )
    parser.add_argument(
        "--offline-cache",
        type=Path,
        default=Path("data/processed/experiments/017_tactical_generalization/offline_eval_cache.json"),
        help="Path to offline evaluation cache JSON",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch device ('cpu')",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("Initializing Experiment 018 configuration...")

    config = Experiment018Config(
        historical_benchmark_path=args.historical_benchmark,
        historical_counterfactual_path=args.historical_counterfactual,
        independent_benchmark_path=args.independent_benchmark,
        independent_counterfactual_path=args.independent_counterfactual,
        base_checkpoint_path=args.base_checkpoint,
        distill_policy_path=args.distill_policy,
        distill_value_path=args.distill_value,
        distill_joint_path=args.distill_joint,
        stockfish_path=args.stockfish_path,
        output_dir=args.output_dir,
        offline_eval_cache_path=args.offline_cache,
        seed=args.seed,
        device=args.device,
    )

    runner = Experiment018Runner(config)
    summary = runner.run_full_experiment()

    verdict = summary["decision_verdict"]["verdict"]
    logger.info(f"MOSAIC Experiment 018 finished successfully. Verdict: {verdict}")


if __name__ == "__main__":
    main()
