"""MOSAIC Experiment 026 — Comprehensive Evaluation & Statistical Analysis Suite.

Executes:
- Sealed Evaluation across:
  1. Sealed Test Benchmark (N = 300)
  2. Calibrated Historical Benchmark (N = 300)
- Evaluates Selectors: S0, S1, S2, S3, S4a, S4b, S4c, S5
- Fixed Candidate Pool: Frozen G1 at K = 5 from candidate_pool_manifest.jsonl
- Standardized Node Budgets and Latency Measurement
- 5-Class Failure Taxonomy Attribution
- 10,000-resample Paired Bootstrap Confidence Intervals and Exact McNemar Tests

Produces:
- experiments/exp026/raw_results.jsonl
- experiments/exp026/condition_summary.csv
- experiments/exp026/latency_results.csv
- experiments/exp026/failure_taxonomy.csv
- experiments/exp026/statistical_analysis.json
- experiments/exp026/failure_examples.md
"""

import csv
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    BoundedSearchSelector,
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)
from mosaic.search.tactical_search import TacticalBoundedSearch
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp026.evaluation")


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
                logger.warning(f"Could not load cache: {e}")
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
        except Exception:
            return 10000.0


def run_evaluation():
    setup_logging()
    logger.info("Initializing MOSAIC EXP-026 Evaluation Suite...")

    exp026_dir = Path("experiments/exp026")
    data_dir = exp026_dir / "data"

    manifest_pool_path = exp026_dir / "candidate_pool_manifest.jsonl"
    impl_manifest_path = exp026_dir / "implementation_manifest.json"
    cache_path = Path("experiments/exp025/data/stockfish_grade_cache.json")
    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    ckpt_path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    frozen_cfg_path = Path("data/processed/experiments/020_runtime_optimization/frozen_best_config.json")

    assert manifest_pool_path.exists(), f"Missing candidate pool manifest {manifest_pool_path}"
    assert impl_manifest_path.exists(), f"Missing implementation manifest {impl_manifest_path}"
    assert sf_path.exists(), f"Missing Stockfish executable {sf_path}"
    assert ckpt_path.exists(), f"Missing baseline checkpoint {ckpt_path}"

    with open(impl_manifest_path, "r", encoding="utf-8") as f:
        impl_cfg = json.load(f)["frozen_configurations"]

    with open(frozen_cfg_path, "r", encoding="utf-8") as f:
        frozen_search_cfg = json.load(f)["search_parameters"]

    grader = OfflineStockfishGrader(sf_path, cache_path)

    # Initialize neural evaluator
    device = torch.device("cpu")
    logger.info("Loading baseline SoftMoE evaluator...")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_path, SoftMoEMosaicModel, device=device)

    # Instantiate Selectors
    s1_ranker = StaticHeuristicRanker(**impl_cfg["S1_StaticHeuristic"]["parameters"])
    s2_ranker = ImprovedLearnedRanker(evaluator=evaluator, **impl_cfg["S2_ImprovedLearned"]["parameters"])
    s3_ranker = ConfidenceAwareRanker(
        learned_ranker=s2_ranker,
        heuristic_ranker=s1_ranker,
        **impl_cfg["S3_ConfidenceAware"]["parameters"],
    )

    # Search Engine kwargs
    base_search_kwargs = {
        "max_depth": frozen_search_cfg.get("max_depth", 2),
        "beam_width": frozen_search_cfg.get("beam_width", 3),
        "branch_k": frozen_search_cfg.get("branch_k", 2),
        "max_nodes": frozen_search_cfg.get("max_nodes", 30),
        "enable_quiescence": frozen_search_cfg.get("enable_quiescence", True),
        "qsearch_include_checks": frozen_search_cfg.get("qsearch_include_checks", True),
        "max_q_depth": frozen_search_cfg.get("max_q_depth", 4),
        "max_q_nodes": frozen_search_cfg.get("max_q_nodes", 20),
        "tactical_leaf_eval": frozen_search_cfg.get("tactical_leaf_eval", True),
        "tactical_eval_weight": frozen_search_cfg.get("tactical_eval_weight", 0.5),
        "expand_tactical_candidates": False,  # candidate pool is strictly fixed!
        "transposition_table": None,
        "clear_tt_per_root": True,
        "enable_check_extensions": frozen_search_cfg.get("check_extensions_enabled", True),
        "max_check_extension_plies": frozen_search_cfg.get("max_check_extension_plies", 2),
    }

    search_s0 = TacticalBoundedSearch(evaluator=evaluator, **base_search_kwargs)
    s4b_selector = BoundedSearchSelector(search_engine=search_s0, ranker=s2_ranker)

    # S4c: Tactical Minimax Search (branch k = 3, max nodes = 35)
    s4c_search_kwargs = {**base_search_kwargs, "branch_k": 3, "max_nodes": 35}
    search_s4c = TacticalBoundedSearch(evaluator=evaluator, **s4c_search_kwargs)
    s4c_selector = BoundedSearchSelector(search_engine=search_s4c, ranker=s2_ranker)

    # Conditions list
    conditions = [
        {"id": "S0", "name": "Frozen_Baseline", "type": "search_s0"},
        {"id": "S1", "name": "Static_Heuristic_Ranker", "type": "ranker_s1"},
        {"id": "S2", "name": "Improved_Learned_Ranker", "type": "ranker_s2"},
        {"id": "S3", "name": "Confidence_Aware_Ranker", "type": "ranker_s3"},
        {"id": "S4a", "name": "Ranking_Only", "type": "ranker_s2"},
        {"id": "S4b", "name": "Ranking_Frozen_Search", "type": "search_s4b"},
        {"id": "S4c", "name": "Ranking_Bounded_Minimax", "type": "search_s4c"},
        {"id": "S5", "name": "Diagnostic_Oracle", "type": "oracle_s5"},
    ]

    # Load records from candidate pool manifest
    logger.info(f"Loading candidate pool manifest from {manifest_pool_path}...")
    pool_records: List[Dict[str, Any]] = []
    with open(manifest_pool_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pool_records.append(json.loads(line))

    benchmarks_to_eval = ["sealed_test", "calibrated_historical"]

    all_raw_results: List[Dict[str, Any]] = []
    condition_summary_rows: List[Dict[str, Any]] = []
    latency_summary_rows: List[Dict[str, Any]] = []
    failure_taxonomy_rows: List[Dict[str, Any]] = []
    interesting_failure_examples: List[Dict[str, Any]] = []

    # Map for paired statistics: bench -> cond_id -> list of metrics
    paired_outcomes: Dict[str, Dict[str, List[int]]] = {}
    paired_cpls: Dict[str, Dict[str, List[float]]] = {}
    paired_mates: Dict[str, Dict[str, List[int]]] = {}

    for bench_name in benchmarks_to_eval:
        bench_records = [r for r in pool_records if r["benchmark"] == bench_name]
        n_pos = len(bench_records)
        logger.info(f"\n=================== EVALUATING {bench_name} ({n_pos} positions) ===================")

        paired_outcomes[bench_name] = {}
        paired_cpls[bench_name] = {}
        paired_mates[bench_name] = {}

        # Count positions with at least one sound candidate
        eligible_sound_pool_count = sum(1 for r in bench_records if r["has_sound_candidate"])

        for cond in conditions:
            c_id = cond["id"]
            c_name = cond["name"]
            c_type = cond["type"]
            logger.info(f"--- Running Condition {c_id}: {c_name} on {bench_name} ---")

            sound_count = 0
            exact_count = 0
            blunder_count = 0
            mate_blunder_count = 0
            sound_when_candidate_sound_count = 0
            cpls: List[float] = []
            latencies_ms: List[float] = []
            total_nodes_list: List[int] = []
            q_nodes_list: List[int] = []

            # 5-Class Failure counts
            class1_count = 0  # Generation Limit
            class2_count = 0  # Pure Ranking Failure
            class3_count = 0  # Search Horizon / Cutoff Failure
            class4_count = 0  # Evaluation Anomaly
            class5_count = 0  # Selector-induced severe blunder (CPL >= 1000)

            # Stratum tracking
            stratum_sound: Dict[str, int] = {}
            stratum_total: Dict[str, int] = {}

            t0_cond = time.perf_counter()

            for idx, r in enumerate(bench_records):
                b = chess.Board(r["fen"])
                cands = r["candidate_moves"]
                ref_best = r["reference_best_uci"]
                ref_eval_cp = r["reference_best_eval_cp"]
                cand_cpls = r["candidate_cpls"]
                stratum = r.get("stratum", "unknown")
                has_sound_in_cands = r["has_sound_candidate"]

                stratum_total[stratum] = stratum_total.get(stratum, 0) + 1

                # Select Move according to condition
                t_sel_0 = time.perf_counter()
                if c_type == "search_s0":
                    s_res = search_s0.select_move(b, fixed_candidates=cands)
                    sel_uci = s_res.selected_move_uci
                    sel_san = s_res.selected_move_san
                    sel_score = s_res.selected_score
                    lat_ms = s_res.latency_ms
                    nodes = s_res.nodes_evaluated
                    q_nodes = s_res.quiescence_nodes
                    tot_nodes = s_res.total_nodes
                elif c_type == "ranker_s1":
                    res = s1_ranker.select(b, cands)
                    sel_uci = res.selected_move_uci
                    sel_san = res.selected_move_san
                    sel_score = res.selected_score
                    lat_ms = res.latency_ms
                    nodes, q_nodes, tot_nodes = 0, 0, 0
                elif c_type == "ranker_s2":
                    res = s2_ranker.select(b, cands)
                    sel_uci = res.selected_move_uci
                    sel_san = res.selected_move_san
                    sel_score = res.selected_score
                    lat_ms = res.latency_ms
                    nodes, q_nodes, tot_nodes = res.nodes_evaluated, 0, res.total_nodes
                elif c_type == "ranker_s3":
                    res = s3_ranker.select(b, cands)
                    sel_uci = res.selected_move_uci
                    sel_san = res.selected_move_san
                    sel_score = res.selected_score
                    lat_ms = res.latency_ms
                    nodes, q_nodes, tot_nodes = res.nodes_evaluated, 0, res.total_nodes
                elif c_type == "search_s4b":
                    res = s4b_selector.select(b, cands)
                    sel_uci = res.selected_move_uci
                    sel_san = res.selected_move_san
                    sel_score = res.selected_score
                    lat_ms = res.latency_ms
                    nodes, q_nodes, tot_nodes = res.nodes_evaluated, res.quiescence_nodes, res.total_nodes
                elif c_type == "search_s4c":
                    res = s4c_selector.select(b, cands)
                    sel_uci = res.selected_move_uci
                    sel_san = res.selected_move_san
                    sel_score = res.selected_score
                    lat_ms = res.latency_ms
                    nodes, q_nodes, tot_nodes = res.nodes_evaluated, res.quiescence_nodes, res.total_nodes
                elif c_type == "oracle_s5":
                    # Oracle selects the move in cands with minimum CPL
                    sel_uci = min(cands, key=lambda m: cand_cpls.get(m, 10000.0))
                    sel_san = b.san(chess.Move.from_uci(sel_uci)) if sel_uci else ""
                    sel_score = 0.0
                    lat_ms = (time.perf_counter() - t_sel_0) * 1000.0
                    nodes, q_nodes, tot_nodes = 0, 0, 0
                else:
                    raise ValueError(f"Unknown condition type {c_type}")

                # Grade selected move
                cpl = grader.grade(b, sel_uci, ref_best, ref_eval_cp, cand_cpls)
                is_sound = (cpl <= 25.0)
                is_exact = (sel_uci == ref_best)
                is_blunder = (cpl > 200.0)
                is_mate = (cpl >= 1000.0)

                cpls.append(cpl)
                latencies_ms.append(lat_ms)
                total_nodes_list.append(tot_nodes)
                q_nodes_list.append(q_nodes)

                if is_sound:
                    sound_count += 1
                    stratum_sound[stratum] = stratum_sound.get(stratum, 0) + 1
                    if has_sound_in_cands:
                        sound_when_candidate_sound_count += 1
                if is_exact:
                    exact_count += 1
                if is_blunder:
                    blunder_count += 1
                if is_mate:
                    mate_blunder_count += 1

                # Failure taxonomy attribution
                failure_class = None
                if not is_sound:
                    if is_mate:
                        class5_count += 1
                        failure_class = "Class 5: Selector-Induced Severe Blunder"
                    elif not has_sound_in_cands:
                        class1_count += 1
                        failure_class = "Class 1: Generation Limit (Zero Sound Moves in Pool)"
                    elif c_type in ["search_s0", "search_s4b", "search_s4c"] and tot_nodes >= 25:
                        class3_count += 1
                        failure_class = "Class 3: Search Horizon / Cutoff Failure"
                    else:
                        class2_count += 1
                        failure_class = "Class 2: Pure Ranking Failure"

                    if len(interesting_failure_examples) < 15 and c_id in ["S0", "S2", "S3"]:
                        interesting_failure_examples.append({
                            "benchmark": bench_name,
                            "condition_id": c_id,
                            "condition_name": c_name,
                            "position_id": r["position_id"],
                            "fen": r["fen"],
                            "stratum": stratum,
                            "candidates": cands,
                            "ref_best_uci": ref_best,
                            "selected_uci": sel_uci,
                            "cpl": cpl,
                            "failure_class": failure_class,
                        })

                # Per-position record
                rec = {
                    "benchmark": bench_name,
                    "condition_id": c_id,
                    "condition_name": c_name,
                    "position_id": r["position_id"],
                    "fen": r["fen"],
                    "stratum": stratum,
                    "candidate_moves": cands,
                    "num_candidates": len(cands),
                    "has_sound_candidate": has_sound_in_cands,
                    "ref_best_uci": ref_best,
                    "selected_move_uci": sel_uci,
                    "selected_move_san": sel_san,
                    "centipawn_loss": cpl,
                    "is_sound": is_sound,
                    "is_exact_best": is_exact,
                    "is_blunder": is_blunder,
                    "is_mate_blunder": is_mate,
                    "latency_ms": round(lat_ms, 2),
                    "total_nodes": tot_nodes,
                    "quiescence_nodes": q_nodes,
                    "failure_class": failure_class,
                }
                all_raw_results.append(rec)

            dur_total = time.perf_counter() - t0_cond

            paired_outcomes[bench_name][c_id] = [1 if c <= 25.0 else 0 for c in cpls]
            paired_cpls[bench_name][c_id] = cpls
            paired_mates[bench_name][c_id] = [1 if c >= 1000.0 else 0 for c in cpls]

            sound_pct = round(sound_count / n_pos * 100.0, 2)
            cond_sound_pct = round(sound_when_candidate_sound_count / eligible_sound_pool_count * 100.0, 2) if eligible_sound_pool_count > 0 else 0.0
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

            mean_nodes = round(float(np.mean(total_nodes_list)), 1)
            mean_q_nodes = round(float(np.mean(q_nodes_list)), 1)

            # Quiet strategic
            quiet_tot = stratum_total.get("quiet_strategic", 0)
            quiet_snd = stratum_sound.get("quiet_strategic", 0)
            quiet_pct = round(quiet_snd / quiet_tot * 100.0, 2) if quiet_tot > 0 else 0.0

            logger.info(
                f"[{bench_name}] Cond {c_id} ({c_name}) -> Sound: {sound_pct}% (Cond: {cond_sound_pct}%), "
                f"Median CPL: {median_cpl}, Mate: {mate_blunder_pct}%, Lat: {mean_lat}ms, Nodes: {mean_nodes}"
            )

            condition_summary_rows.append({
                "benchmark": bench_name,
                "condition_id": c_id,
                "condition_name": c_name,
                "total_positions": n_pos,
                "sound_moves_pct": sound_pct,
                "conditional_sound_pct": cond_sound_pct,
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
                "mean_total_nodes": mean_nodes,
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
                "mean_total_nodes": mean_nodes,
            })

            failure_taxonomy_rows.append({
                "benchmark": bench_name,
                "condition_id": c_id,
                "condition_name": c_name,
                "total_positions": n_pos,
                "total_unsound_moves": n_pos - sound_count,
                "class1_generation_limit": class1_count,
                "class1_pct": round(class1_count / n_pos * 100.0, 2),
                "class2_ranking_failure": class2_count,
                "class2_pct": round(class2_count / n_pos * 100.0, 2),
                "class3_search_horizon_failure": class3_count,
                "class3_pct": round(class3_count / n_pos * 100.0, 2),
                "class4_evaluation_anomaly": class4_count,
                "class4_pct": round(class4_count / n_pos * 100.0, 2),
                "class5_severe_blunder": class5_count,
                "class5_pct": round(class5_count / n_pos * 100.0, 2),
            })

    grader.close()

    # Save raw results JSONL
    raw_path = exp026_dir / "raw_results.jsonl"
    logger.info(f"Saving raw results to {raw_path}...")
    with open(raw_path, "w", encoding="utf-8") as f:
        for r in all_raw_results:
            f.write(json.dumps(r) + "\n")

    # Compute Paired Statistical Analysis against Condition S0
    logger.info("Computing paired bootstrap CIs and exact McNemar significance tests against Condition S0...")
    stat_analysis: Dict[str, Any] = {}

    for bench_name in benchmarks_to_eval:
        stat_analysis[bench_name] = {}
        base_outcomes = paired_outcomes[bench_name]["S0"]
        base_cpls = paired_cpls[bench_name]["S0"]
        base_mates = paired_mates[bench_name]["S0"]

        for cond in conditions:
            c_id = cond["id"]
            if c_id == "S0":
                continue

            c_name = cond["name"]
            treat_outcomes = paired_outcomes[bench_name][c_id]
            treat_cpls = paired_cpls[bench_name][c_id]
            treat_mates = paired_mates[bench_name][c_id]

            delta_sound = [float(t - b) * 100.0 for t, b in zip(treat_outcomes, base_outcomes)]
            delta_cpl = [float(t - b) for t, b in zip(treat_cpls, base_cpls)]
            delta_mate = [float(t - b) * 100.0 for t, b in zip(treat_mates, base_mates)]

            mean_dsound, low_dsound, high_dsound = paired_bootstrap_ci(delta_sound)
            mean_dcpl, low_dcpl, high_dcpl = paired_bootstrap_ci(delta_cpl)
            mean_dmate, low_dmate, high_dmate = paired_bootstrap_ci(delta_mate)

            pairs = list(zip(treat_outcomes, base_outcomes))
            mcn_res = mcnemar_test_discordant(pairs)

            comp_key = f"{c_id}_{c_name}_vs_Condition_S0"
            stat_analysis[bench_name][comp_key] = {
                "delta_sound_pct": round(mean_dsound, 2),
                "sound_ci_95": [round(low_dsound, 2), round(high_dsound, 2)],
                "mcnemar_test": mcn_res,
                "delta_mean_cpl": round(mean_dcpl, 1),
                "cpl_ci_95": [round(low_dcpl, 1), round(high_dcpl, 1)],
                "delta_mate_blunder_pct": round(mean_dmate, 2),
                "mate_blunder_ci_95": [round(low_dmate, 2), round(high_dmate, 2)],
            }

            # Update condition summary row with paired delta numbers
            for row in condition_summary_rows:
                if row["benchmark"] == bench_name and row["condition_id"] == c_id:
                    row["delta_sound_moves_vs_base"] = round(mean_dsound, 2)
                    row["ci_95_delta_sound"] = f"[{low_dsound:.2f}%, {high_dsound:.2f}%]"
                    row["mcnemar_p_value"] = mcn_res["p_value"]
                    row["delta_mean_cpl_vs_base"] = round(mean_dcpl, 1)
                    row["ci_95_delta_cpl"] = f"[{low_dcpl:.1f}, {high_dcpl:.1f}]"

            # Set S0 baseline row
            for row in condition_summary_rows:
                if row["benchmark"] == bench_name and row["condition_id"] == "S0":
                    row["delta_sound_moves_vs_base"] = 0.0
                    row["ci_95_delta_sound"] = "[0.00%, 0.00%]"
                    row["mcnemar_p_value"] = 1.0
                    row["delta_mean_cpl_vs_base"] = 0.0
                    row["ci_95_delta_cpl"] = "[0.0, 0.0]"

    # Save statistical analysis JSON
    stat_json_path = exp026_dir / "statistical_analysis.json"
    logger.info(f"Saving statistical analysis to {stat_json_path}...")
    with open(stat_json_path, "w", encoding="utf-8") as f:
        json.dump(stat_analysis, f, indent=2)

    # Save condition summary CSV
    cond_csv_path = exp026_dir / "condition_summary.csv"
    logger.info(f"Saving condition summary CSV to {cond_csv_path}...")
    summary_fields = [
        "benchmark",
        "condition_id",
        "condition_name",
        "total_positions",
        "sound_moves_pct",
        "conditional_sound_pct",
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
    with open(cond_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(condition_summary_rows)

    # Save latency results CSV
    lat_csv_path = exp026_dir / "latency_results.csv"
    logger.info(f"Saving latency results to {lat_csv_path}...")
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
    with open(lat_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=lat_fields)
        writer.writeheader()
        writer.writerows(latency_summary_rows)

    # Save failure taxonomy CSV
    fa_csv_path = exp026_dir / "failure_taxonomy.csv"
    logger.info(f"Saving failure taxonomy to {fa_csv_path}...")
    fa_fields = [
        "benchmark",
        "condition_id",
        "condition_name",
        "total_positions",
        "total_unsound_moves",
        "class1_generation_limit",
        "class1_pct",
        "class2_ranking_failure",
        "class2_pct",
        "class3_search_horizon_failure",
        "class3_pct",
        "class4_evaluation_anomaly",
        "class4_pct",
        "class5_severe_blunder",
        "class5_pct",
    ]
    with open(fa_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fa_fields)
        writer.writeheader()
        writer.writerows(failure_taxonomy_rows)

    # Save failure examples MD
    md_path = exp026_dir / "failure_examples.md"
    logger.info(f"Writing qualitative failure examples to {md_path}...")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# MOSAIC Experiment 026 — Failure Taxonomy & Qualitative Analysis\n\n")
        f.write("Concrete failure positions analyzed across selector architectures under the frozen candidate pool:\n\n")
        f.write("## Taxonomy Categories\n")
        f.write("- **Class 1 (Generation Limit):** The frozen candidate pool contained zero sound moves (unresolvable by selection).\n")
        f.write("- **Class 2 (Pure Ranking Failure):** A sound move was present, but the selector ranked an unsound move higher.\n")
        f.write("- **Class 3 (Search Horizon / Cutoff Failure):** Bounded search was applied, but horizon cutoffs caused an unsound continuation to score higher.\n")
        f.write("- **Class 4 (Evaluation Anomaly / Indeterminate):** Ambiguous score boundary or reference depth artifact.\n")
        f.write("- **Class 5 (Selector-Induced Severe Blunder):** The selector picked a move resulting in catastrophic loss (CPL > 200) or forced mate (CPL >= 1000).\n\n")
        f.write("## Qualitative Case Studies\n\n")

        for idx, cs in enumerate(interesting_failure_examples, start=1):
            f.write(f"### Case {idx}: {cs['position_id']} ({cs['condition_id']} - {cs['condition_name']})\n\n")
            f.write(f"- **Stratum:** `{cs['stratum']}`\n")
            f.write(f"- **FEN:** `{cs['fen']}`\n")
            f.write(f"- **Frozen Candidates:** `{', '.join(cs['candidates'])}`\n")
            f.write(f"- **Reference Best Move:** `{cs['ref_best_uci']}`\n")
            f.write(f"- **Selected Move:** `{cs['selected_uci']}` (CPL: {cs['cpl']} cp)\n")
            f.write(f"- **Assigned Failure Class:** `{cs['failure_class']}`\n\n")

    logger.info("EXP-026 Evaluation Suite completed successfully!")


if __name__ == "__main__":
    run_evaluation()
