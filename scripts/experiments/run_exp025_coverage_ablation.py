"""MOSAIC Experiment 025 — Candidate Coverage Ablation & Proposal Quality.

Executes:
- Phase 4: Candidate-Only Coverage Ablation across:
  1. Dev Benchmark (N = 100)
  2. Val Benchmark (N = 100)
  3. Sealed Test Benchmark (N = 300)
  4. Calibrated Historical Benchmark (N = 300)
- Across Generators: G0, G1, G2, G3, G4, G5, G6
- Across Candidate Budgets K in {3, 5, 8, 12, uncapped}

Produces:
- experiments/exp025/candidate_coverage.jsonl
- experiments/exp025/coverage_summary.csv
- experiments/exp025/coverage_ablation_analysis.json
- experiments/exp025/data/stockfish_grade_cache.json
"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import chess.engine
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode, ProposedCandidate
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp025.coverage_ablation")


def normal_cdf(z: float) -> float:
    """Standard normal cumulative distribution function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def paired_bootstrap_ci(
    diffs: List[float],
    num_bootstrap: int = 10000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Computes paired bootstrap confidence interval for mean difference."""
    rng = np.random.default_rng(seed)
    arr = np.array(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean_obs = float(np.mean(arr))
    boot_means = np.mean(rng.choice(arr, size=(num_bootstrap, n), replace=True), axis=1)
    alpha = 1.0 - ci_level
    low = float(np.percentile(boot_means, 100 * (alpha / 2)))
    high = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return mean_obs, low, high


def mcnemar_test_discordant(pairs: List[Tuple[int, int]]) -> Dict[str, Any]:
    """Computes McNemar test on paired binary outcomes (1=success, 0=failure).
    pairs: list of (treatment_outcome, baseline_outcome)
    b: treatment=1, baseline=0 (treatment advantage)
    c: treatment=0, baseline=1 (baseline advantage)
    """
    b = sum(1 for t, base in pairs if t == 1 and base == 0)
    c = sum(1 for t, base in pairs if t == 0 and base == 1)
    total_discordant = b + c
    if total_discordant == 0:
        return {
            "b_treatment_wins": 0,
            "c_baseline_wins": 0,
            "total_discordant": 0,
            "chi2": 0.0,
            "p_value": 1.0,
        }

    # McNemar with Edwards continuity correction
    z = (abs(b - c) - 1.0) / math.sqrt(total_discordant)
    chi2 = z ** 2
    p_val = max(0.0, min(1.0, 2.0 * (1.0 - normal_cdf(abs(z)))))
    return {
        "b_treatment_wins": b,
        "c_baseline_wins": c,
        "total_discordant": total_discordant,
        "chi2": round(float(chi2), 4),
        "p_value": round(float(p_val), 5),
    }


class OfflineStockfishGrader:
    """Offline Stockfish grader with disk and in-memory cache."""

    def __init__(self, stockfish_path: Path, cache_path: Path):
        self.stockfish_path = stockfish_path
        self.cache_path = cache_path
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self.cache: Dict[str, Dict[str, float]] = {}
        self._dirty_count = 0

        if self.cache_path.exists():
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self.cache = json.load(f)
                logger.info(f"Loaded {len(self.cache)} cached positions from {self.cache_path}")
            except Exception as e:
                logger.warning(f"Could not load cache from {self.cache_path}: {e}")
                self.cache = {}

    def get_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(str(self.stockfish_path))
            self._engine.configure({"Threads": 2, "Hash": 128})
        return self._engine

    def save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2)
        self._dirty_count = 0

    def close(self):
        if self._dirty_count > 0:
            self.save_cache()
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def grade(
        self,
        board: chess.Board,
        move_uci: str,
        ref_best_uci: str,
        ref_best_eval_cp: float,
        candidate_cpls: Dict[str, float],
    ) -> float:
        """Computes or retrieves centipawn loss for given move."""
        if move_uci == ref_best_uci:
            return 0.0

        if move_uci in candidate_cpls:
            return float(candidate_cpls[move_uci])

        fen = board.fen()
        fen_key = " ".join(fen.split()[:4])
        if fen_key in self.cache and move_uci in self.cache[fen_key]:
            return self.cache[fen_key][move_uci]

        try:
            m_obj = chess.Move.from_uci(move_uci)
            if m_obj not in board.legal_moves:
                return 10000.0

            eng = self.get_engine()
            b_after = board.copy()
            b_after.push(m_obj)
            info = eng.analyse(b_after, chess.engine.Limit(depth=12, time=0.03))
            s_obj = info["score"].white() if board.turn == chess.WHITE else info["score"].black()
            if s_obj.is_mate():
                mv = s_obj.mate()
                sc = 10000.0 if (mv and mv > 0) else -10000.0
            else:
                sc = float(s_obj.score() or 0.0)

            cpl = max(0.0, ref_best_eval_cp - sc)
            cpl = round(float(cpl), 1)

            if fen_key not in self.cache:
                self.cache[fen_key] = {}
            self.cache[fen_key][move_uci] = cpl
            self._dirty_count += 1
            if self._dirty_count >= 50:
                self.save_cache()
            return cpl
        except Exception as e:
            logger.warning(f"Grading error for move {move_uci} on {fen}: {e}")
            return 10000.0


def run_coverage_ablation():
    setup_logging()
    logger.info("Initializing MOSAIC EXP-025 Coverage Ablation...")

    # Paths
    exp025_dir = Path("experiments/exp025")
    data_dir = exp025_dir / "data"
    cache_path = data_dir / "stockfish_grade_cache.json"

    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    assert sf_path.exists(), f"Missing Stockfish executable at {sf_path}"

    ckpt_baseline = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    assert ckpt_baseline.exists(), f"Missing baseline checkpoint at {ckpt_baseline}"

    grader = OfflineStockfishGrader(sf_path, cache_path)

    # Initialize baseline neural evaluator
    device = torch.device("cpu")
    logger.info("Loading baseline SoftMoE evaluator...")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_baseline, SoftMoEMosaicModel, device=device)

    # Benchmark datasets
    benchmarks = {
        "dev": data_dir / "exp025_dev_benchmark.jsonl",
        "val": data_dir / "exp025_val_benchmark.jsonl",
        "sealed_test": data_dir / "exp025_sealed_test_benchmark.jsonl",
        "calibrated_historical": data_dir / "exp025_calibrated_historical_benchmark.jsonl",
    }

    # Generators and budgets
    generator_modes = [
        GeneratorMode.G0,
        GeneratorMode.G1,
        GeneratorMode.G2,
        GeneratorMode.G3,
        GeneratorMode.G4,
        GeneratorMode.G5,
        GeneratorMode.G6,
    ]
    budgets = [3, 5, 8, 12, None]  # None = uncapped

    all_coverage_records: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for bench_name, bench_path in benchmarks.items():
        if not bench_path.exists():
            logger.warning(f"Benchmark file {bench_path} not found. Skipping.")
            continue

        logger.info(f"Loading benchmark {bench_name} from {bench_path}...")
        positions: List[Dict[str, Any]] = []
        with open(bench_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    positions.append(json.loads(line))

        n_pos = len(positions)
        logger.info(f"Benchmark {bench_name} contains {n_pos} positions.")

        # Precompute policy top moves for all positions
        logger.info(f"Precomputing neural policy priors for {bench_name}...")
        policy_priors: List[List[Tuple[chess.Move, float]]] = []
        boards: List[chess.Board] = []
        for p in positions:
            b = chess.Board(p["fen"])
            boards.append(b)
            eval_res = evaluator.evaluate(b)
            policy_priors.append(eval_res.top_moves)

        logger.info(f"Running candidate generation ablations for {bench_name}...")
        for mode in generator_modes:
            for K in budgets:
                budget_label = "uncapped" if K is None else f"K={K}"
                t0 = time.perf_counter()

                gen = CandidateGenerator(mode=mode, candidate_budget=K)

                exact_covered_count = 0
                sound_covered_count = 0
                zero_sound_count = 0
                total_candidates = 0
                first_sound_ranks: List[int] = []

                # Per-stratum metrics
                stratum_stats: Dict[str, Dict[str, int]] = {}

                for i, p in enumerate(positions):
                    b = boards[i]
                    policy_moves = policy_priors[i]
                    ref_best = p.get("reference_best_uci", "")
                    ref_eval_cp = float(p.get("reference_best_eval_cp", 0.0))
                    cand_cpls = {k: float(v) for k, v in p.get("candidate_cpls", {}).items()}
                    stratum = p.get("stratum", "unknown")

                    if stratum not in stratum_stats:
                        stratum_stats[stratum] = {"total": 0, "exact": 0, "sound": 0, "zero_sound": 0}
                    stratum_stats[stratum]["total"] += 1

                    # Generate detailed proposals
                    props = gen.generate_detailed(b, policy_moves, reference_best_uci=ref_best)
                    total_candidates += len(props)

                    exact_in_set = any(pr.move.uci() == ref_best for pr in props)
                    if exact_in_set:
                        exact_covered_count += 1
                        stratum_stats[stratum]["exact"] += 1

                    # Grade candidates
                    has_sound = False
                    first_rank = None
                    prop_details: List[Dict[str, Any]] = []

                    for rank_idx, pr in enumerate(props, start=1):
                        m_uci = pr.move.uci()
                        cpl = grader.grade(b, m_uci, ref_best, ref_eval_cp, cand_cpls)
                        is_sound = (cpl <= 25.0)

                        if is_sound and not has_sound:
                            has_sound = True
                            first_rank = rank_idx
                            first_sound_ranks.append(rank_idx)

                        prop_details.append({
                            "uci": m_uci,
                            "source_tag": pr.source_tag,
                            "priority": round(pr.priority_score, 2),
                            "cpl": cpl,
                            "is_sound": is_sound,
                        })

                    if has_sound:
                        sound_covered_count += 1
                        stratum_stats[stratum]["sound"] += 1
                    else:
                        zero_sound_count += 1
                        stratum_stats[stratum]["zero_sound"] += 1

                    # Record per-position record
                    record = {
                        "benchmark": bench_name,
                        "position_id": p.get("position_id", f"{bench_name}_{i}"),
                        "fen": p["fen"],
                        "generator": mode.value,
                        "budget": budget_label,
                        "k_int": K if K is not None else -1,
                        "ref_best_uci": ref_best,
                        "exact_covered": exact_in_set,
                        "sound_covered": has_sound,
                        "zero_sound_candidates": not has_sound,
                        "num_candidates": len(props),
                        "first_sound_rank": first_rank,
                        "stratum": stratum,
                        "proposals": prop_details,
                    }
                    all_coverage_records.append(record)

                dur_s = time.perf_counter() - t0
                exact_rate = round(exact_covered_count / n_pos * 100.0, 2)
                sound_rate = round(sound_covered_count / n_pos * 100.0, 2)
                zero_rate = round(zero_sound_count / n_pos * 100.0, 2)
                mean_cands = round(total_candidates / n_pos, 2)
                mean_first_rank = round(float(np.mean(first_sound_ranks)), 2) if first_sound_ranks else None

                logger.info(
                    f"[{bench_name}] {mode.value} ({budget_label}) -> "
                    f"Exact: {exact_rate}%, Sound: {sound_rate}%, ZeroSound: {zero_rate}%, "
                    f"MeanCands: {mean_cands}, Time: {dur_s:.2f}s"
                )

                summary_rows.append({
                    "benchmark": bench_name,
                    "generator": mode.value,
                    "budget": budget_label,
                    "num_positions": n_pos,
                    "exact_covered_count": exact_covered_count,
                    "exact_covered_pct": exact_rate,
                    "sound_covered_count": sound_covered_count,
                    "sound_covered_pct": sound_rate,
                    "zero_sound_count": zero_sound_count,
                    "zero_sound_pct": zero_rate,
                    "mean_candidates": mean_cands,
                    "mean_first_sound_rank": mean_first_rank,
                    "duration_sec": round(dur_s, 2),
                })

    grader.close()

    # Save coverage records JSONL
    coverage_jsonl_path = exp025_dir / "candidate_coverage.jsonl"
    logger.info(f"Saving per-position coverage records to {coverage_jsonl_path}...")
    with open(coverage_jsonl_path, "w", encoding="utf-8") as f:
        for rec in all_coverage_records:
            f.write(json.dumps(rec) + "\n")

    # Save summary CSV
    summary_csv_path = exp025_dir / "coverage_summary.csv"
    logger.info(f"Saving summary CSV to {summary_csv_path}...")
    fieldnames = [
        "benchmark",
        "generator",
        "budget",
        "num_positions",
        "exact_covered_count",
        "exact_covered_pct",
        "sound_covered_count",
        "sound_covered_pct",
        "zero_sound_count",
        "zero_sound_pct",
        "mean_candidates",
        "mean_first_sound_rank",
        "duration_sec",
    ]
    with open(summary_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Perform Paired Bootstrap CIs and McNemar Significance Tests against G0 Baseline
    logger.info("Computing paired bootstrap CIs and McNemar significance tests...")
    statistical_analysis: Dict[str, Any] = {}

    for bench_name in benchmarks.keys():
        statistical_analysis[bench_name] = {}
        # Find baseline G0 records
        base_records_by_pos: Dict[str, Dict[str, Any]] = {}
        for r in all_coverage_records:
            if r["benchmark"] == bench_name and r["generator"] == "G0" and r["budget"] == "K=5":
                base_records_by_pos[r["position_id"]] = r

        if not base_records_by_pos:
            # Fallback to uncapped G0
            for r in all_coverage_records:
                if r["benchmark"] == bench_name and r["generator"] == "G0" and r["budget"] == "uncapped":
                    base_records_by_pos[r["position_id"]] = r

        for mode in generator_modes:
            if mode == GeneratorMode.G0:
                continue

            for K in [5, None]:
                b_label = "uncapped" if K is None else f"K={K}"
                comp_key = f"{mode.value}_{b_label}_vs_G0"

                treat_records_by_pos: Dict[str, Dict[str, Any]] = {}
                for r in all_coverage_records:
                    if r["benchmark"] == bench_name and r["generator"] == mode.value and r["budget"] == b_label:
                        treat_records_by_pos[r["position_id"]] = r

                # Align positions
                sound_diffs: List[float] = []
                exact_diffs: List[float] = []
                mcnemar_sound_pairs: List[Tuple[int, int]] = []
                mcnemar_exact_pairs: List[Tuple[int, int]] = []

                for pos_id, b_rec in base_records_by_pos.items():
                    if pos_id in treat_records_by_pos:
                        t_rec = treat_records_by_pos[pos_id]
                        b_sound = 1 if b_rec["sound_covered"] else 0
                        t_sound = 1 if t_rec["sound_covered"] else 0
                        sound_diffs.append(float(t_sound - b_sound) * 100.0)
                        mcnemar_sound_pairs.append((t_sound, b_sound))

                        b_exact = 1 if b_rec["exact_covered"] else 0
                        t_exact = 1 if t_rec["exact_covered"] else 0
                        exact_diffs.append(float(t_exact - b_exact) * 100.0)
                        mcnemar_exact_pairs.append((t_exact, b_exact))

                if sound_diffs:
                    mean_sdiff, low_s, high_s = paired_bootstrap_ci(sound_diffs)
                    mean_ediff, low_e, high_e = paired_bootstrap_ci(exact_diffs)
                    mcn_sound = mcnemar_test_discordant(mcnemar_sound_pairs)
                    mcn_exact = mcnemar_test_discordant(mcnemar_exact_pairs)

                    statistical_analysis[bench_name][comp_key] = {
                        "delta_sound_covered_pct": round(mean_sdiff, 2),
                        "sound_ci_95": [round(low_s, 2), round(high_s, 2)],
                        "mcnemar_sound": mcn_sound,
                        "delta_exact_covered_pct": round(mean_ediff, 2),
                        "exact_ci_95": [round(low_e, 2), round(high_e, 2)],
                        "mcnemar_exact": mcn_exact,
                    }

    analysis_json_path = exp025_dir / "coverage_ablation_analysis.json"
    logger.info(f"Saving statistical analysis to {analysis_json_path}...")
    with open(analysis_json_path, "w", encoding="utf-8") as f:
        json.dump(statistical_analysis, f, indent=2)

    logger.info("MOSAIC EXP-025 Candidate Coverage Ablation completed successfully!")


if __name__ == "__main__":
    run_coverage_ablation()
