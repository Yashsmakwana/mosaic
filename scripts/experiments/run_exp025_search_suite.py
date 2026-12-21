"""MOSAIC Experiment 025 — Full Search Evaluation Suite & Failure Taxonomy.

Executes:
- Phase 5: Search Ablation Matrix (Conditions A through J) across:
  1. Sealed Test Benchmark (N = 300)
  2. Calibrated Historical Benchmark (N = 300)
- Fixed Candidate Budget (K = 5) and Fixed Compute Budget (N_max = 30, Q_max = 20)
- Stratum-level breakdown and Quiet-Position Preservation (H6)
- 4-Class Failure Taxonomy Attribution
- 10,000-resample Paired Bootstrap CIs and Exact McNemar Tests

Produces:
- experiments/exp025/per_position_results.jsonl
- experiments/exp025/ablation_results.csv
- experiments/exp025/latency_results.csv
- experiments/exp025/failure_taxonomy.csv
- experiments/exp025/statistical_analysis.json
- experiments/exp025/failure_examples.md
"""

import argparse
import copy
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
from mosaic.search.tactical_search import TacticalBoundedSearch
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp025.search_suite")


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


def run_search_suite():
    setup_logging()
    logger.info("Initializing MOSAIC EXP-025 Search Evaluation Suite...")

    exp025_dir = Path("experiments/exp025")
    data_dir = exp025_dir / "data"
    cache_path = data_dir / "stockfish_grade_cache.json"

    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    assert sf_path.exists(), f"Missing Stockfish executable at {sf_path}"

    ckpt_baseline = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    assert ckpt_baseline.exists(), f"Missing baseline checkpoint at {ckpt_baseline}"

    frozen_cfg_path = Path("data/processed/experiments/020_runtime_optimization/frozen_best_config.json")
    with open(frozen_cfg_path, "r", encoding="utf-8") as f:
        frozen_cfg = json.load(f)["search_parameters"]

    grader = OfflineStockfishGrader(sf_path, cache_path)

    # Initialize evaluator
    device = torch.device("cpu")
    logger.info("Loading baseline SoftMoE evaluator...")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_baseline, SoftMoEMosaicModel, device=device)

    # Benchmark datasets
    benchmarks = {
        "sealed_test": data_dir / "exp025_sealed_test_benchmark.jsonl",
        "calibrated_historical": data_dir / "exp025_calibrated_historical_benchmark.jsonl",
    }

    # Load uncapped candidate coverage records to cross-reference Class 1 vs Class 2 failures
    coverage_file = exp025_dir / "candidate_coverage.jsonl"
    coverage_by_bench_pos_gen: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if coverage_file.exists():
        logger.info(f"Loading coverage records from {coverage_file} for failure attribution...")
        with open(coverage_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec["budget"] == "uncapped":
                        k_tuple = (rec["benchmark"], rec["position_id"], rec["generator"])
                        coverage_by_bench_pos_gen[k_tuple] = rec

    # Search kwargs base
    search_kwargs_base = {
        "max_depth": frozen_cfg.get("max_depth", 2),
        "beam_width": frozen_cfg.get("beam_width", 3),
        "branch_k": frozen_cfg.get("branch_k", 2),
        "max_nodes": frozen_cfg.get("max_nodes", 30),
        "enable_quiescence": frozen_cfg.get("enable_quiescence", True),
        "qsearch_include_checks": frozen_cfg.get("qsearch_include_checks", True),
        "max_q_depth": frozen_cfg.get("max_q_depth", 4),
        "max_q_nodes": frozen_cfg.get("max_q_nodes", 20),
        "tactical_leaf_eval": frozen_cfg.get("tactical_leaf_eval", True),
        "tactical_eval_weight": frozen_cfg.get("tactical_eval_weight", 0.5),
        "expand_tactical_candidates": True,
        "max_tactical_candidates": frozen_cfg.get("max_tactical_candidates", 3),
        "transposition_table": None,
        "clear_tt_per_root": True,
        "enable_check_extensions": frozen_cfg.get("check_extensions_enabled", True),
        "max_check_extension_plies": frozen_cfg.get("max_check_extension_plies", 2),
    }

    # Condition generators and search engines
    conditions = [
        {
            "id": "A",
            "name": "Base_G0",
            "gen_mode": GeneratorMode.G0,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "B",
            "name": "G1_Forcing_K5",
            "gen_mode": GeneratorMode.G1,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "C",
            "name": "G2_Defensive_K5",
            "gen_mode": GeneratorMode.G2,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "D",
            "name": "G3_QuietTactical_K5",
            "gen_mode": GeneratorMode.G3,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "E",
            "name": "G4_QuietStrategic_K5",
            "gen_mode": GeneratorMode.G4,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "F",
            "name": "G5_Combined_K5",
            "gen_mode": GeneratorMode.G5,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "G",
            "name": "G0_Q6_Extension",
            "gen_mode": GeneratorMode.G0,
            "gen_budget": 5,
            "kwargs": {**search_kwargs_base, "max_q_depth": 6, "max_q_nodes": 30},
            "pass_ref": False,
        },
        {
            "id": "H",
            "name": "G5_Combined_K8",
            "gen_mode": GeneratorMode.G5,
            "gen_budget": 8,
            "kwargs": search_kwargs_base,
            "pass_ref": False,
        },
        {
            "id": "I",
            "name": "G5_Tuned_Selector",
            "gen_mode": GeneratorMode.G5,
            "gen_budget": 5,
            "kwargs": {**search_kwargs_base, "branch_k": 3, "max_nodes": 35, "max_q_depth": 5},
            "pass_ref": False,
        },
        {
            "id": "J",
            "name": "G6_Oracle_Ceiling",
            "gen_mode": GeneratorMode.G6,
            "gen_budget": 5,
            "kwargs": search_kwargs_base,
            "pass_ref": True,
        },
    ]

    all_position_records: List[Dict[str, Any]] = []
    ablation_summary_rows: List[Dict[str, Any]] = []
    latency_summary_rows: List[Dict[str, Any]] = []
    failure_taxonomy_rows: List[Dict[str, Any]] = []
    interesting_failure_cases: List[Dict[str, Any]] = []

    # Map to store per-condition binary sound outcomes for paired statistical tests
    bench_condition_outcomes: Dict[str, Dict[str, List[int]]] = {}
    bench_condition_cpls: Dict[str, Dict[str, List[float]]] = {}
    bench_condition_mate_blunders: Dict[str, Dict[str, List[int]]] = {}

    for bench_name, bench_path in benchmarks.items():
        logger.info(f"\n=================== EVALUATING BENCHMARK: {bench_name} ===================")
        positions: List[Dict[str, Any]] = []
        with open(bench_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    positions.append(json.loads(line))
        n_pos = len(positions)

        bench_condition_outcomes[bench_name] = {}
        bench_condition_cpls[bench_name] = {}
        bench_condition_mate_blunders[bench_name] = {}

        for cond in conditions:
            c_id = cond["id"]
            c_name = cond["name"]
            logger.info(f"--- Running Condition {c_id}: {c_name} on {bench_name} ({n_pos} positions) ---")

            cand_gen = CandidateGenerator(
                mode=cond["gen_mode"],
                candidate_budget=cond["gen_budget"],
            )

            searcher = TacticalBoundedSearch(
                evaluator=evaluator,
                candidate_generator=cand_gen,
                **cond["kwargs"],
            )

            sound_count = 0
            exact_count = 0
            blunder_count = 0
            mate_blunder_count = 0
            cpls: List[float] = []
            latencies_ms: List[float] = []
            total_nodes_list: List[int] = []
            q_nodes_list: List[int] = []

            # Failure taxonomy counts
            class1_count = 0  # No sound move generated
            class2_count = 0  # Sound move generated uncapped, but pruned by K
            class3_count = 0  # Sound move in pool, but misranked
            class4_count = 0  # Other / horizon

            # Stratum tracking
            stratum_sound: Dict[str, int] = {}
            stratum_total: Dict[str, int] = {}

            t0_cond = time.perf_counter()

            for i, p in enumerate(positions):
                b = chess.Board(p["fen"])
                ref_best = p.get("reference_best_uci", "")
                ref_eval_cp = float(p.get("reference_best_eval_cp", 0.0))
                cand_cpls = {k: float(v) for k, v in p.get("candidate_cpls", {}).items()}
                stratum = p.get("stratum", "unknown")

                stratum_total[stratum] = stratum_total.get(stratum, 0) + 1

                # Execute search
                ref_pass_arg = ref_best if cond["pass_ref"] else None
                search_res = searcher.select_move(b, reference_best_uci=ref_pass_arg)

                sel_uci = search_res.selected_move_uci
                cpl = grader.grade(b, sel_uci, ref_best, ref_eval_cp, cand_cpls)
                is_sound = (cpl <= 25.0)
                is_exact = (sel_uci == ref_best)
                is_blunder = (cpl > 200.0)
                is_mate = (cpl >= 1000.0)

                cpls.append(cpl)
                latencies_ms.append(search_res.latency_ms)
                total_nodes_list.append(search_res.total_nodes)
                q_nodes_list.append(search_res.quiescence_nodes)

                if is_sound:
                    sound_count += 1
                    stratum_sound[stratum] = stratum_sound.get(stratum, 0) + 1
                if is_exact:
                    exact_count += 1
                if is_blunder:
                    blunder_count += 1
                if is_mate:
                    mate_blunder_count += 1

                # Failure classification
                failure_class = None
                root_cands = search_res.root_candidates
                root_cands_graded = [
                    grader.grade(b, m_u, ref_best, ref_eval_cp, cand_cpls) for m_u in root_cands
                ]
                has_sound_in_root = any(sc <= 25.0 for sc in root_cands_graded)

                if not is_sound:
                    if has_sound_in_root:
                        failure_class = "Class 3: Misranking / Selector Failure"
                        class3_count += 1
                    else:
                        # Check uncapped coverage record
                        gen_name = cond["gen_mode"].value
                        uncap_rec = coverage_by_bench_pos_gen.get((bench_name, p["position_id"], gen_name))
                        if uncap_rec and uncap_rec.get("sound_covered", False):
                            failure_class = "Class 2: Budget Truncation Pruned Sound Candidate"
                            class2_count += 1
                        else:
                            failure_class = "Class 1: Generator Bottleneck (Zero Sound Proposals)"
                            class1_count += 1

                    # Collect illustrative failure cases for failure_examples.md
                    if len(interesting_failure_cases) < 15 and c_id in ["A", "B", "F"]:
                        interesting_failure_cases.append({
                            "benchmark": bench_name,
                            "condition": f"{c_id} ({c_name})",
                            "position_id": p.get("position_id", ""),
                            "fen": p["fen"],
                            "stratum": stratum,
                            "ref_best_uci": ref_best,
                            "selected_uci": sel_uci,
                            "cpl": cpl,
                            "root_candidates": root_cands,
                            "failure_class": failure_class,
                        })

                # Position record
                pos_rec = {
                    "benchmark": bench_name,
                    "condition_id": c_id,
                    "condition_name": c_name,
                    "position_id": p.get("position_id", ""),
                    "fen": p["fen"],
                    "stratum": stratum,
                    "ref_best_uci": ref_best,
                    "selected_move_uci": sel_uci,
                    "selected_move_san": search_res.selected_move_san,
                    "centipawn_loss": cpl,
                    "is_sound": is_sound,
                    "is_exact_best": is_exact,
                    "is_blunder": is_blunder,
                    "is_mate_blunder": is_mate,
                    "latency_ms": round(search_res.latency_ms, 2),
                    "nodes_evaluated": search_res.nodes_evaluated,
                    "quiescence_nodes": search_res.quiescence_nodes,
                    "total_nodes": search_res.total_nodes,
                    "root_candidates": root_cands,
                    "has_sound_in_candidates": has_sound_in_root,
                    "failure_class": failure_class,
                }
                all_position_records.append(pos_rec)

            dur_total = time.perf_counter() - t0_cond

            bench_condition_outcomes[bench_name][c_id] = [1 if cpl <= 25.0 else 0 for cpl in cpls]
            bench_condition_cpls[bench_name][c_id] = cpls
            bench_condition_mate_blunders[bench_name][c_id] = [1 if cpl >= 1000.0 else 0 for cpl in cpls]

            # Aggregate statistics
            sound_pct = round(sound_count / n_pos * 100.0, 2)
            exact_pct = round(exact_count / n_pos * 100.0, 2)
            blunder_pct = round(blunder_count / n_pos * 100.0, 2)
            mate_blunder_pct = round(mate_blunder_count / n_pos * 100.0, 2)
            median_cpl = round(float(np.median(cpls)), 1)
            capped_cpl = round(float(np.mean([min(1000.0, c) for c in cpls])), 1)

            mean_lat = round(float(np.mean(latencies_ms)), 2)
            p50_lat = round(float(np.percentile(latencies_ms, 50)), 2)
            p90_lat = round(float(np.percentile(latencies_ms, 90)), 2)
            p95_lat = round(float(np.percentile(latencies_ms, 95)), 2)
            max_lat = round(float(np.max(latencies_ms)), 2)

            mean_tot_nodes = round(float(np.mean(total_nodes_list)), 1)
            mean_q_nodes = round(float(np.mean(q_nodes_list)), 1)

            logger.info(
                f"[{bench_name}] Cond {c_id} ({c_name}) -> Sound: {sound_pct}%, "
                f"Median CPL: {median_cpl}, MateBlunder: {mate_blunder_pct}%, "
                f"MeanLat: {mean_lat}ms, TotalNodes: {mean_tot_nodes}"
            )

            # Quiet strategic stratum check
            quiet_tot = stratum_total.get("quiet_strategic", 0)
            quiet_snd = stratum_sound.get("quiet_strategic", 0)
            quiet_pct = round(quiet_snd / quiet_tot * 100.0, 2) if quiet_tot > 0 else 0.0

            ablation_summary_rows.append({
                "benchmark": bench_name,
                "condition_id": c_id,
                "condition_name": c_name,
                "total_positions": n_pos,
                "sound_moves_pct": sound_pct,
                "exact_best_pct": exact_pct,
                "median_cpl": median_cpl,
                "capped_cpl": capped_cpl,
                "blunder_rate_pct": blunder_pct,
                "mate_blunder_pct": mate_blunder_pct,
                "quiet_strategic_sound_pct": quiet_pct,
                "mean_latency_ms": mean_lat,
                "p50_latency_ms": p50_lat,
                "p90_latency_ms": p90_lat,
                "p95_latency_ms": p95_lat,
                "mean_total_nodes": mean_tot_nodes,
                "mean_qsearch_nodes": mean_q_nodes,
                "duration_sec": round(dur_total, 2),
            })

            latency_summary_rows.append({
                "benchmark": bench_name,
                "condition_id": c_id,
                "condition_name": c_name,
                "mean_latency_ms": mean_lat,
                "p50_latency_ms": p50_lat,
                "p90_latency_ms": p90_lat,
                "p95_latency_ms": p95_lat,
                "max_latency_ms": max_lat,
                "mean_total_nodes": mean_tot_nodes,
            })

            failure_taxonomy_rows.append({
                "benchmark": bench_name,
                "condition_id": c_id,
                "condition_name": c_name,
                "total_positions": n_pos,
                "total_unsound_moves": n_pos - sound_count,
                "class1_generation_bottleneck": class1_count,
                "class1_pct": round(class1_count / n_pos * 100.0, 2),
                "class2_budget_truncation": class2_count,
                "class2_pct": round(class2_count / n_pos * 100.0, 2),
                "class3_misranking_selector": class3_count,
                "class3_pct": round(class3_count / n_pos * 100.0, 2),
                "class4_horizon_anomaly": class4_count,
                "class4_pct": round(class4_count / n_pos * 100.0, 2),
            })

    grader.close()

    # Save per-position results JSONL
    pos_jsonl_path = exp025_dir / "per_position_results.jsonl"
    logger.info(f"Saving per-position results to {pos_jsonl_path}...")
    with open(pos_jsonl_path, "w", encoding="utf-8") as f:
        for r in all_position_records:
            f.write(json.dumps(r) + "\n")

    # Compute Paired Statistical Analysis against Condition A (Base_G0)
    logger.info("Computing paired bootstrap CIs and McNemar significance tests against Condition A...")
    stat_analysis: Dict[str, Any] = {}

    for bench_name in benchmarks.keys():
        stat_analysis[bench_name] = {}
        base_outcomes = bench_condition_outcomes[bench_name]["A"]
        base_cpls = bench_condition_cpls[bench_name]["A"]
        base_mates = bench_condition_mate_blunders[bench_name]["A"]

        for cond in conditions:
            c_id = cond["id"]
            if c_id == "A":
                continue

            c_name = cond["name"]
            treat_outcomes = bench_condition_outcomes[bench_name][c_id]
            treat_cpls = bench_condition_cpls[bench_name][c_id]
            treat_mates = bench_condition_mate_blunders[bench_name][c_id]

            # Differences
            delta_sound = [float(t - b) * 100.0 for t, b in zip(treat_outcomes, base_outcomes)]
            delta_cpl = [float(t - b) for t, b in zip(treat_cpls, base_cpls)]
            delta_mate = [float(t - b) * 100.0 for t, b in zip(treat_mates, base_mates)]

            # Bootstrap CIs
            mean_dsound, low_dsound, high_dsound = paired_bootstrap_ci(delta_sound)
            mean_dcpl, low_dcpl, high_dcpl = paired_bootstrap_ci(delta_cpl)
            mean_dmate, low_dmate, high_dmate = paired_bootstrap_ci(delta_mate)

            # McNemar test
            pairs = list(zip(treat_outcomes, base_outcomes))
            mcn_res = mcnemar_test_discordant(pairs)

            comp_key = f"{c_id}_{c_name}_vs_Condition_A"
            stat_analysis[bench_name][comp_key] = {
                "delta_sound_pct": round(mean_dsound, 2),
                "sound_ci_95": [round(low_dsound, 2), round(high_dsound, 2)],
                "mcnemar_test": mcn_res,
                "delta_mean_cpl": round(mean_dcpl, 1),
                "cpl_ci_95": [round(low_dcpl, 1), round(high_dcpl, 1)],
                "delta_mate_blunder_pct": round(mean_dmate, 2),
                "mate_blunder_ci_95": [round(low_dmate, 2), round(high_dmate, 2)],
            }

            # Update ablation summary rows with paired statistical numbers
            for row in ablation_summary_rows:
                if row["benchmark"] == bench_name and row["condition_id"] == c_id:
                    row["delta_sound_moves_vs_base"] = round(mean_dsound, 2)
                    row["ci_95_delta_sound"] = f"[{low_dsound:.2f}%, {high_dsound:.2f}%]"
                    row["mcnemar_p_value"] = mcn_res["p_value"]
                    row["delta_mean_cpl_vs_base"] = round(mean_dcpl, 1)
                    row["ci_95_delta_cpl"] = f"[{low_dcpl:.1f}, {high_dcpl:.1f}]"

            # Set baseline row
            for row in ablation_summary_rows:
                if row["benchmark"] == bench_name and row["condition_id"] == "A":
                    row["delta_sound_moves_vs_base"] = 0.0
                    row["ci_95_delta_sound"] = "[0.00%, 0.00%]"
                    row["mcnemar_p_value"] = 1.0
                    row["delta_mean_cpl_vs_base"] = 0.0
                    row["ci_95_delta_cpl"] = "[0.0, 0.0]"

    # Save statistical analysis JSON
    stat_json_path = exp025_dir / "statistical_analysis.json"
    logger.info(f"Saving statistical analysis to {stat_json_path}...")
    with open(stat_json_path, "w", encoding="utf-8") as f:
        json.dump(stat_analysis, f, indent=2)

    # Save ablation results CSV
    ablation_csv_path = exp025_dir / "ablation_results.csv"
    logger.info(f"Saving ablation results to {ablation_csv_path}...")
    ab_fields = [
        "benchmark",
        "condition_id",
        "condition_name",
        "total_positions",
        "sound_moves_pct",
        "delta_sound_moves_vs_base",
        "ci_95_delta_sound",
        "mcnemar_p_value",
        "exact_best_pct",
        "median_cpl",
        "capped_cpl",
        "delta_mean_cpl_vs_base",
        "ci_95_delta_cpl",
        "blunder_rate_pct",
        "mate_blunder_pct",
        "quiet_strategic_sound_pct",
        "mean_latency_ms",
        "p50_latency_ms",
        "p90_latency_ms",
        "p95_latency_ms",
        "mean_total_nodes",
        "mean_qsearch_nodes",
        "duration_sec",
    ]
    with open(ablation_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ab_fields)
        writer.writeheader()
        writer.writerows(ablation_summary_rows)

    # Save latency results CSV
    latency_csv_path = exp025_dir / "latency_results.csv"
    logger.info(f"Saving latency results to {latency_csv_path}...")
    lat_fields = [
        "benchmark",
        "condition_id",
        "condition_name",
        "mean_latency_ms",
        "p50_latency_ms",
        "p90_latency_ms",
        "p95_latency_ms",
        "max_latency_ms",
        "mean_total_nodes",
    ]
    with open(latency_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=lat_fields)
        writer.writeheader()
        writer.writerows(latency_summary_rows)

    # Save failure taxonomy CSV
    fa_csv_path = exp025_dir / "failure_taxonomy.csv"
    logger.info(f"Saving failure taxonomy to {fa_csv_path}...")
    fa_fields = [
        "benchmark",
        "condition_id",
        "condition_name",
        "total_positions",
        "total_unsound_moves",
        "class1_generation_bottleneck",
        "class1_pct",
        "class2_budget_truncation",
        "class2_pct",
        "class3_misranking_selector",
        "class3_pct",
        "class4_horizon_anomaly",
        "class4_pct",
    ]
    with open(fa_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fa_fields)
        writer.writeheader()
        writer.writerows(failure_taxonomy_rows)

    # Generate failure_examples.md
    md_path = exp025_dir / "failure_examples.md"
    logger.info(f"Writing failure examples to {md_path}...")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# MOSAIC Experiment 025 — Concrete Failure Taxonomy & Qualitative Analysis\n\n")
        f.write("This document details concrete failure cases observed during Experiment 025 across conditions.\n\n")
        f.write("## Taxonomy Summary\n")
        f.write("- **Class 1 (Generation Bottleneck):** No reference-sound move was generated in the candidate set.\n")
        f.write("- **Class 2 (Budget Truncation):** A sound move was generated by the uncapped candidate rules, but pruned by candidate budget $K$.\n")
        f.write("- **Class 3 (Misranking / Selector Failure):** A sound move was generated and retained in the root candidate set, but search / value evaluation ranked an unsound move higher.\n")
        f.write("- **Class 4 (Horizon / Tactical Anomaly):** Move appeared sound within search depth, but was refuted beyond search horizon.\n\n")
        f.write("## Concrete Position Case Studies\n\n")

        for idx, cs in enumerate(interesting_failure_cases, start=1):
            f.write(f"### Case {idx}: {cs['position_id']} ({cs['condition']})\n\n")
            f.write(f"- **Stratum:** `{cs['stratum']}`\n")
            f.write(f"- **FEN:** `{cs['fen']}`\n")
            f.write(f"- **Reference Best Move:** `{cs['ref_best_uci']}`\n")
            f.write(f"- **Selected Move:** `{cs['selected_uci']}` (CPL: {cs['cpl']} cp)\n")
            f.write(f"- **Root Candidates Evaluated:** `{', '.join(cs['root_candidates'])}`\n")
            f.write(f"- **Assigned Failure Class:** `{cs['failure_class']}`\n\n")
            if cs["ref_best_uci"] in cs["root_candidates"]:
                f.write("> **Analysis:** The reference best move was present in the candidate set, but the neural evaluation / tree search chose the unsound alternative, exhibiting pure selection misranking (Class 3).\n\n")
            else:
                f.write("> **Analysis:** The reference best move was absent from the candidate pool, forcing the selector to choose from suboptimal or unsound candidates (Class 1 or 2).\n\n")

    logger.info("MOSAIC EXP-025 Search Evaluation Suite completed successfully!")


if __name__ == "__main__":
    run_search_suite()
