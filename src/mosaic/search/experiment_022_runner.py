"""MOSAIC Experiment 022 Runner: Incremental Adaptive Search and Latency Optimization.

Coordinates:
1. Baseline fixed searches: Config A (Fixed 100), Config B (Fixed 200), Config C (Fixed 400).
2. Staged Restart Controller C Reference: Config D (restarts search at each tier from scratch).
3. Incremental Adaptive Controller C: Config E (reuses search tree and completed leaves across budget tiers).
4. Single-Invocation Dynamic Search: Config F (allocates target budget in a single pass directly from root signals).
5. Comprehensive microsecond profiling and repeated-work telemetry.
6. Dual-benchmark evaluation: Historical (N=160) and Independent (N=300).
7. Rigorous paired uncertainty analysis and preregistered criteria evaluation.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.adaptive_search import CombinedAdaptiveController
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.experiment_013_runner import OfflineStockfishGrader
from mosaic.search.experiment_020s_runner import PositionAdapter
from mosaic.search.incremental_search import (
    IncrementalAdaptiveSearch,
    SingleInvocationAdaptiveSearch,
    StagedRestartAdaptiveSearch,
)
from mosaic.search.profiler import SearchProfiler
from mosaic.search.scaling_search import ScalingTacticalSearch
from mosaic.utils.logging import get_logger

logger = get_logger("search.experiment_022_runner")


@dataclass
class Experiment022Config:
    """Paths and runtime settings for Experiment 022."""

    historical_benchmark_path: Path = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")
    independent_benchmark_path: Path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")
    model_checkpoint_path: Path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    stockfish_path: Path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    output_dir: Path = Path("data/processed/experiments/022_incremental_search")
    offline_eval_cache_path: Optional[Path] = None
    seed: int = 42
    device: str = "cpu"
    torch_threads: int = 4


def compute_bootstrap_ci(values: List[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    arr = np.array(values, dtype=np.float64)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    return (float(np.percentile(boot_means, alpha * 100)), float(np.percentile(boot_means, (1.0 - alpha) * 100)))


def compute_paired_difference_ci(diffs: List[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float]:
    if not diffs:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    arr = np.array(diffs, dtype=np.float64)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    return (float(np.percentile(boot_means, alpha * 100)), float(np.percentile(boot_means, (1.0 - alpha) * 100)))


@dataclass
class IncrementalBenchmarkMetrics:
    """Summary metrics for an evaluated configuration on a benchmark in Experiment 022."""

    config_id: str
    config_name: str
    benchmark_name: str
    num_positions: int

    # Move quality metrics
    median_cpl: float
    capped_cpl_1000: float
    sound_moves_pct: float
    sound_ci95: Tuple[float, float]
    blunder_rate_200_pct: float
    mate_blunder_rate_1000_pct: float
    legal_moves_pct: float

    # Node & Latency metrics
    mean_total_nodes: float
    median_total_nodes: float
    max_total_nodes: int
    mean_quiescence_nodes: float
    mean_tree_nodes: float
    mean_latency_ms: float
    median_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float

    # Profiling breakdown (mean ms & events)
    mean_time_neural_forward_ms: float
    mean_time_eval_cache_lookup_ms: float
    mean_time_move_generation_ms: float
    mean_time_board_operations_ms: float
    mean_time_candidate_sorting_ms: float
    mean_time_quiescence_logic_ms: float
    mean_time_controller_decision_ms: float
    mean_time_search_overhead_ms: float
    mean_repeated_tree_nodes: float
    mean_repeated_quiescence_nodes: float
    mean_repeated_board_pushes: float
    mean_tier_restarts_count: float

    # Paired deltas vs Config C (Fixed 400)
    paired_vs_400_delta_nodes_pct: float = 0.0
    paired_vs_400_delta_cpl_median: float = 0.0
    paired_vs_400_delta_sound_pct: float = 0.0
    paired_vs_400_sound_ci95: Tuple[float, float] = (0.0, 0.0)
    paired_vs_400_delta_latency_pct: float = 0.0

    # Paired deltas vs Config D (Staged Restart Reference)
    paired_vs_staged_delta_latency_ms: float = 0.0
    paired_vs_staged_speedup_factor: float = 1.0
    paired_vs_staged_wasted_nodes_avoided: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config_id": self.config_id,
            "config_name": self.config_name,
            "benchmark_name": self.benchmark_name,
            "num_positions": self.num_positions,
            "median_cpl": round(self.median_cpl, 2),
            "capped_cpl_1000": round(self.capped_cpl_1000, 2),
            "sound_moves_pct": round(self.sound_moves_pct, 2),
            "sound_ci95": [round(self.sound_ci95[0], 2), round(self.sound_ci95[1], 2)],
            "blunder_rate_200_pct": round(self.blunder_rate_200_pct, 2),
            "mate_blunder_rate_1000_pct": round(self.mate_blunder_rate_1000_pct, 2),
            "legal_moves_pct": round(self.legal_moves_pct, 2),
            "mean_total_nodes": round(self.mean_total_nodes, 2),
            "median_total_nodes": round(self.median_total_nodes, 2),
            "max_total_nodes": self.max_total_nodes,
            "mean_quiescence_nodes": round(self.mean_quiescence_nodes, 2),
            "mean_tree_nodes": round(self.mean_tree_nodes, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "mean_time_neural_forward_ms": round(self.mean_time_neural_forward_ms, 2),
            "mean_time_eval_cache_lookup_ms": round(self.mean_time_eval_cache_lookup_ms, 2),
            "mean_time_move_generation_ms": round(self.mean_time_move_generation_ms, 2),
            "mean_time_board_operations_ms": round(self.mean_time_board_operations_ms, 2),
            "mean_time_candidate_sorting_ms": round(self.mean_time_candidate_sorting_ms, 2),
            "mean_time_quiescence_logic_ms": round(self.mean_time_quiescence_logic_ms, 2),
            "mean_time_controller_decision_ms": round(self.mean_time_controller_decision_ms, 2),
            "mean_time_search_overhead_ms": round(self.mean_time_search_overhead_ms, 2),
            "mean_repeated_tree_nodes": round(self.mean_repeated_tree_nodes, 2),
            "mean_repeated_quiescence_nodes": round(self.mean_repeated_quiescence_nodes, 2),
            "mean_repeated_board_pushes": round(self.mean_repeated_board_pushes, 2),
            "mean_tier_restarts_count": round(self.mean_tier_restarts_count, 2),
            "paired_vs_400_delta_nodes_pct": round(self.paired_vs_400_delta_nodes_pct, 2),
            "paired_vs_400_delta_cpl_median": round(self.paired_vs_400_delta_cpl_median, 2),
            "paired_vs_400_delta_sound_pct": round(self.paired_vs_400_delta_sound_pct, 2),
            "paired_vs_400_sound_ci95": [round(self.paired_vs_400_sound_ci95[0], 2), round(self.paired_vs_400_sound_ci95[1], 2)],
            "paired_vs_400_delta_latency_pct": round(self.paired_vs_400_delta_latency_pct, 2),
            "paired_vs_staged_delta_latency_ms": round(self.paired_vs_staged_delta_latency_ms, 2),
            "paired_vs_staged_speedup_factor": round(self.paired_vs_staged_speedup_factor, 2),
            "paired_vs_staged_wasted_nodes_avoided": round(self.paired_vs_staged_wasted_nodes_avoided, 2),
        }


class Experiment022Runner:
    """Coordinates execution, profiling, and validation for Experiment 022."""

    def __init__(self, config: Experiment022Config):
        self.cfg = config
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        torch.set_num_threads(self.cfg.torch_threads)
        logger.info(f"Loading Value-Distilled SoftMoE model from {self.cfg.model_checkpoint_path}")
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=self.cfg.model_checkpoint_path,
            model_class=SoftMoEMosaicModel,
            device=torch.device(self.cfg.device),
        )

        cache_p = self.cfg.offline_eval_cache_path or (self.cfg.output_dir / "offline_eval_cache.json")
        self.grader = OfflineStockfishGrader(
            stockfish_path=self.cfg.stockfish_path,
            cache_path=cache_p,
        )

    def load_benchmark(self, path: Path) -> List[Dict[str, Any]]:
        positions = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    positions.append(json.loads(line))
        return positions

    def _create_engine(self, config_id: str, profiler: SearchProfiler):
        if config_id == "cfg_fixed_100":
            return ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=100,
                max_q_nodes=100,
                max_q_depth=4,
                profiler=profiler,
            )
        elif config_id == "cfg_fixed_200":
            return ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=200,
                max_q_nodes=200,
                max_q_depth=6,
                profiler=profiler,
            )
        elif config_id == "cfg_fixed_400":
            return ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=400,
                max_q_nodes=400,
                max_q_depth=6,
                profiler=profiler,
            )
        elif config_id == "cfg_ctrl_c_staged":
            return StagedRestartAdaptiveSearch(
                evaluator=self.evaluator,
                controller=CombinedAdaptiveController(),
                profiler=profiler,
            )
        elif config_id == "cfg_ctrl_c_incremental":
            return IncrementalAdaptiveSearch(
                evaluator=self.evaluator,
                controller=CombinedAdaptiveController(),
                profiler=profiler,
            )
        elif config_id == "cfg_single_invocation":
            return SingleInvocationAdaptiveSearch(
                evaluator=self.evaluator,
                profiler=profiler,
            )
        else:
            raise ValueError(f"Unknown configuration ID: {config_id}")

    def evaluate_configuration(
        self,
        config_id: str,
        config_name: str,
        benchmark_name: str,
        positions: List[Dict[str, Any]],
    ) -> Tuple[IncrementalBenchmarkMetrics, List[Dict[str, Any]]]:
        """Runs evaluation for a single configuration across all benchmark positions."""
        profiler = SearchProfiler(enabled=True)
        engine = self._create_engine(config_id, profiler)

        records: List[Dict[str, Any]] = []
        cpls: List[float] = []
        capped_cpls: List[float] = []
        sound_flags: List[float] = []
        blunder_flags: List[float] = []
        mate_blunder_flags: List[float] = []
        legal_flags: List[float] = []
        latencies: List[float] = []
        total_nodes_list: List[int] = []
        tree_nodes_list: List[int] = []
        q_nodes_list: List[int] = []

        # Profiling accumulators
        t_neural_list: List[float] = []
        t_cache_list: List[float] = []
        t_movegen_list: List[float] = []
        t_boardops_list: List[float] = []
        t_candsort_list: List[float] = []
        t_qsearch_list: List[float] = []
        t_ctrl_list: List[float] = []
        t_overhead_list: List[float] = []
        rep_tree_list: List[int] = []
        rep_q_list: List[int] = []
        rep_pushes_list: List[int] = []
        tier_restarts_list: List[int] = []

        for p_idx, p_data in enumerate(positions):
            fen = p_data["fen"]
            board = chess.Board(fen)
            pos_id = p_data.get("position_id", f"pos_{p_idx}")
            track = p_data.get("track", "Unknown")

            adapter = PositionAdapter(
                fen=fen,
                candidate_cpls=p_data.get("candidate_cpls", {}),
                reference_best_eval_cp=p_data.get("reference_best_eval_cp", 0.0),
                reference_best_uci=p_data.get("reference_best_uci", ""),
            )

            # Clear cache between positions to ensure strict isolation
            self.evaluator.clear_cache()

            # Execute search
            res = engine.select_move(board)

            # Move legality
            move_uci = res.selected_move_uci
            is_legal = False
            if move_uci:
                try:
                    mv = chess.Move.from_uci(move_uci)
                    is_legal = mv in board.legal_moves
                except Exception:
                    is_legal = False

            # Grade move via Offline Stockfish
            cpl = self.grader.grade_move(board, adapter, move_uci)
            capped_cpl = min(1000.0, cpl)
            is_sound = 1.0 if cpl <= 25.0 else 0.0
            is_blunder = 1.0 if cpl > 200.0 else 0.0
            is_mate_blunder = 1.0 if cpl >= 1000.0 else 0.0

            cpls.append(cpl)
            capped_cpls.append(capped_cpl)
            sound_flags.append(is_sound)
            blunder_flags.append(is_blunder)
            mate_blunder_flags.append(is_mate_blunder)
            legal_flags.append(1.0 if is_legal else 0.0)
            latencies.append(res.latency_ms)
            total_nodes_list.append(res.total_nodes)
            tree_nodes_list.append(res.nodes_evaluated)
            q_nodes_list.append(res.quiescence_nodes)

            # Extract profiling
            prof = res.profile_metrics or {}
            t_neural_list.append(prof.get("time_neural_forward_ms", 0.0))
            t_cache_list.append(prof.get("time_eval_cache_lookup_ms", 0.0))
            t_movegen_list.append(prof.get("time_move_generation_ms", 0.0))
            t_boardops_list.append(prof.get("time_board_operations_ms", 0.0))
            t_candsort_list.append(prof.get("time_candidate_sorting_ms", 0.0))
            t_qsearch_list.append(prof.get("time_quiescence_logic_ms", 0.0))
            t_ctrl_list.append(prof.get("time_controller_decision_ms", 0.0))
            t_overhead_list.append(prof.get("time_search_overhead_ms", 0.0))
            rep_tree_list.append(prof.get("repeated_tree_nodes", 0))
            rep_q_list.append(prof.get("repeated_quiescence_nodes", 0))
            rep_pushes_list.append(prof.get("repeated_board_pushes", 0))
            tier_restarts_list.append(prof.get("tier_restarts_count", 0))

            stopping_reason = getattr(res, "stopping_reason", getattr(res, "termination_reason", "unknown"))

            rec = {
                "config_id": config_id,
                "config_name": config_name,
                "benchmark_name": benchmark_name,
                "position_id": pos_id,
                "track": track,
                "fen": fen,
                "selected_move_uci": move_uci,
                "selected_move_san": res.selected_move_san,
                "is_legal": is_legal,
                "cpl": cpl,
                "capped_cpl": capped_cpl,
                "is_sound": bool(is_sound),
                "is_blunder": bool(is_blunder),
                "is_mate_blunder": bool(is_mate_blunder),
                "total_nodes": res.total_nodes,
                "nodes_evaluated": res.nodes_evaluated,
                "quiescence_nodes": res.quiescence_nodes,
                "latency_ms": res.latency_ms,
                "stopping_reason": stopping_reason,
                "completed_depth": res.completed_depth,
                "profile_metrics": prof,
            }
            records.append(rec)

        # Save grader cache incrementally
        self.grader.save_cache()

        # Compute summary metrics
        num_pos = len(positions)
        sound_ci = compute_bootstrap_ci(sound_flags, seed=self.cfg.seed)

        metrics = IncrementalBenchmarkMetrics(
            config_id=config_id,
            config_name=config_name,
            benchmark_name=benchmark_name,
            num_positions=num_pos,
            median_cpl=float(np.median(cpls)),
            capped_cpl_1000=float(np.mean(capped_cpls)),
            sound_moves_pct=float(np.mean(sound_flags) * 100.0),
            sound_ci95=(sound_ci[0] * 100.0, sound_ci[1] * 100.0),
            blunder_rate_200_pct=float(np.mean(blunder_flags) * 100.0),
            mate_blunder_rate_1000_pct=float(np.mean(mate_blunder_flags) * 100.0),
            legal_moves_pct=float(np.mean(legal_flags) * 100.0),
            mean_total_nodes=float(np.mean(total_nodes_list)),
            median_total_nodes=float(np.median(total_nodes_list)),
            max_total_nodes=int(np.max(total_nodes_list)) if total_nodes_list else 0,
            mean_quiescence_nodes=float(np.mean(q_nodes_list)),
            mean_tree_nodes=float(np.mean(tree_nodes_list)),
            mean_latency_ms=float(np.mean(latencies)),
            median_latency_ms=float(np.median(latencies)),
            p90_latency_ms=float(np.percentile(latencies, 90)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            mean_time_neural_forward_ms=float(np.mean(t_neural_list)),
            mean_time_eval_cache_lookup_ms=float(np.mean(t_cache_list)),
            mean_time_move_generation_ms=float(np.mean(t_movegen_list)),
            mean_time_board_operations_ms=float(np.mean(t_boardops_list)),
            mean_time_candidate_sorting_ms=float(np.mean(t_candsort_list)),
            mean_time_quiescence_logic_ms=float(np.mean(t_qsearch_list)),
            mean_time_controller_decision_ms=float(np.mean(t_ctrl_list)),
            mean_time_search_overhead_ms=float(np.mean(t_overhead_list)),
            mean_repeated_tree_nodes=float(np.mean(rep_tree_list)),
            mean_repeated_quiescence_nodes=float(np.mean(rep_q_list)),
            mean_repeated_board_pushes=float(np.mean(rep_pushes_list)),
            mean_tier_restarts_count=float(np.mean(tier_restarts_list)),
        )

        return metrics, records

    def run_suite(self) -> Dict[str, Any]:
        """Runs full Experiment 022 benchmark suite across all 6 configurations."""
        hist_positions = self.load_benchmark(self.cfg.historical_benchmark_path)
        ind_positions = self.load_benchmark(self.cfg.independent_benchmark_path)

        logger.info(f"Loaded {len(hist_positions)} Historical and {len(ind_positions)} Independent positions.")

        config_definitions = [
            ("cfg_fixed_100", "Config A (Fixed 100 Nodes)"),
            ("cfg_fixed_200", "Config B (Fixed 200 Nodes)"),
            ("cfg_fixed_400", "Config C (Fixed 400 Nodes)"),
            ("cfg_ctrl_c_staged", "Config D (Staged Restart Reference)"),
            ("cfg_ctrl_c_incremental", "Config E (Incremental Adaptive Controller C)"),
            ("cfg_single_invocation", "Config F (Single-Invocation Dynamic Search)"),
        ]

        all_predictions: List[Dict[str, Any]] = []
        historical_metrics: Dict[str, IncrementalBenchmarkMetrics] = {}
        independent_metrics: Dict[str, IncrementalBenchmarkMetrics] = {}

        # Dictionary mapping (benchmark, config_id) -> list of records for paired delta calculations
        records_by_bench_cfg: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

        # 1. Historical Benchmark Evaluation (N=160)
        logger.info("=== Running Historical Benchmark Evaluations (N=160) ===")
        for cfg_id, cfg_name in config_definitions:
            logger.info(f"Evaluating {cfg_name} on Historical Benchmark...")
            m, recs = self.evaluate_configuration(cfg_id, cfg_name, "historical", hist_positions)
            historical_metrics[cfg_id] = m
            records_by_bench_cfg[("historical", cfg_id)] = recs
            all_predictions.extend(recs)

        # 2. Independent Benchmark Evaluation (N=300)
        logger.info("=== Running Independent Benchmark Evaluations (N=300) ===")
        for cfg_id, cfg_name in config_definitions:
            logger.info(f"Evaluating {cfg_name} on Independent Benchmark...")
            m, recs = self.evaluate_configuration(cfg_id, cfg_name, "independent", ind_positions)
            independent_metrics[cfg_id] = m
            records_by_bench_cfg[("independent", cfg_id)] = recs
            all_predictions.extend(recs)

        # 3. Compute Paired Deltas vs Config C (Fixed 400) and Config D (Staged Restart)
        for bench_name, metrics_dict in [("historical", historical_metrics), ("independent", independent_metrics)]:
            ref_400_recs = records_by_bench_cfg[(bench_name, "cfg_fixed_400")]
            ref_400_m = metrics_dict["cfg_fixed_400"]
            staged_recs = records_by_bench_cfg[(bench_name, "cfg_ctrl_c_staged")]
            staged_m = metrics_dict["cfg_ctrl_c_staged"]

            for cfg_id, m in metrics_dict.items():
                target_recs = records_by_bench_cfg[(bench_name, cfg_id)]

                # Paired deltas vs Config C (Fixed 400)
                m.paired_vs_400_delta_nodes_pct = (
                    ((m.mean_total_nodes - ref_400_m.mean_total_nodes) / ref_400_m.mean_total_nodes) * 100.0
                    if ref_400_m.mean_total_nodes > 0 else 0.0
                )
                m.paired_vs_400_delta_cpl_median = m.median_cpl - ref_400_m.median_cpl
                m.paired_vs_400_delta_sound_pct = m.sound_moves_pct - ref_400_m.sound_moves_pct
                m.paired_vs_400_delta_latency_pct = (
                    ((m.mean_latency_ms - ref_400_m.mean_latency_ms) / ref_400_m.mean_latency_ms) * 100.0
                    if ref_400_m.mean_latency_ms > 0 else 0.0
                )

                # Paired sound differences (per-position difference)
                paired_sound_diffs = [
                    (1.0 if tr["is_sound"] else 0.0) - (1.0 if r4["is_sound"] else 0.0)
                    for tr, r4 in zip(target_recs, ref_400_recs)
                ]
                ci_diff = compute_paired_difference_ci(paired_sound_diffs, seed=self.cfg.seed)
                m.paired_vs_400_sound_ci95 = (ci_diff[0] * 100.0, ci_diff[1] * 100.0)

                # Paired deltas vs Config D (Staged Restart Reference)
                m.paired_vs_staged_delta_latency_ms = m.mean_latency_ms - staged_m.mean_latency_ms
                m.paired_vs_staged_speedup_factor = (
                    staged_m.mean_latency_ms / m.mean_latency_ms if m.mean_latency_ms > 0 else 1.0
                )
                m.paired_vs_staged_wasted_nodes_avoided = staged_m.mean_repeated_tree_nodes - m.mean_repeated_tree_nodes

        # 4. Save Raw Predictions JSONL
        pred_path = self.cfg.output_dir / "predictions_incremental_search.jsonl"
        logger.info(f"Saving {len(all_predictions)} prediction records to {pred_path}")
        with open(pred_path, "w", encoding="utf-8") as f:
            for rec in all_predictions:
                f.write(json.dumps(rec) + "\n")

        # 5. Evaluate Preregistered Criteria for Config E and Config F
        criteria_evaluation = self._evaluate_preregistered_criteria(independent_metrics)

        # 6. Build Summary Dict
        summary = {
            "experiment": "MOSAIC Experiment 022",
            "title": "Incremental Adaptive Search and Latency Optimization",
            "historical_metrics": {k: v.to_dict() for k, v in historical_metrics.items()},
            "independent_metrics": {k: v.to_dict() for k, v in independent_metrics.items()},
            "criteria_evaluation": criteria_evaluation,
            "total_evaluations": len(all_predictions),
            "grader_cache_size": len(self.grader.cache),
        }

        summary_path = self.cfg.output_dir / "experiment_022_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        return summary

    def _evaluate_preregistered_criteria(
        self,
        ind_metrics: Dict[str, IncrementalBenchmarkMetrics],
    ) -> Dict[str, Any]:
        """Evaluates all 7 preregistered criteria on the Independent Benchmark (N=300)."""
        ref_400 = ind_metrics["cfg_fixed_400"]
        ctrl_inc = ind_metrics["cfg_ctrl_c_incremental"]
        single_inv = ind_metrics["cfg_single_invocation"]
        staged_ref = ind_metrics["cfg_ctrl_c_staged"]

        # Criterion 1: Latency <= 75.0 ms on laptop CPU
        c1_inc_pass = ctrl_inc.mean_latency_ms <= 75.0
        c1_sin_pass = single_inv.mean_latency_ms <= 75.0

        # Criterion 2: Compute savings >= 40% fewer nodes than fixed 400
        inc_node_savings = ((ref_400.mean_total_nodes - ctrl_inc.mean_total_nodes) / ref_400.mean_total_nodes) * 100.0
        sin_node_savings = ((ref_400.mean_total_nodes - single_inv.mean_total_nodes) / ref_400.mean_total_nodes) * 100.0
        c2_inc_pass = inc_node_savings >= 40.0
        c2_sin_pass = sin_node_savings >= 40.0

        # Criterion 3: Soundness <= 2.0 percentage point reduction evaluated with paired uncertainty
        # Non-inferiority requires lower bound >= -2.0%
        c3_inc_point_delta = ctrl_inc.sound_moves_pct - ref_400.sound_moves_pct
        c3_inc_ci = ctrl_inc.paired_vs_400_sound_ci95
        c3_inc_definitive = c3_inc_ci[0] >= -2.0
        c3_inc_consistent = c3_inc_point_delta >= -2.0

        c3_sin_point_delta = single_inv.sound_moves_pct - ref_400.sound_moves_pct
        c3_sin_ci = single_inv.paired_vs_400_sound_ci95
        c3_sin_definitive = c3_sin_ci[0] >= -2.0
        c3_sin_consistent = c3_sin_point_delta >= -2.0

        # Criterion 4: CPL retention <= 25 cp worse than fixed 400
        c4_inc_cpl_delta = ctrl_inc.median_cpl - ref_400.median_cpl
        c4_sin_cpl_delta = single_inv.median_cpl - ref_400.median_cpl
        c4_inc_pass = c4_inc_cpl_delta <= 25.0
        c4_sin_pass = c4_sin_cpl_delta <= 25.0

        # Criterion 5: Tactical safety: no material increase in mate-blunder rate (<= +1.0% margin)
        c5_inc_mate_delta = ctrl_inc.mate_blunder_rate_1000_pct - ref_400.mate_blunder_rate_1000_pct
        c5_sin_mate_delta = single_inv.mate_blunder_rate_1000_pct - ref_400.mate_blunder_rate_1000_pct
        c5_inc_pass = c5_inc_mate_delta <= 1.0
        c5_sin_pass = c5_sin_mate_delta <= 1.0

        # Criterion 6: Correctness: 100% legal moves
        c6_inc_pass = ctrl_inc.legal_moves_pct == 100.0
        c6_sin_pass = single_inv.legal_moves_pct == 100.0

        # Criterion 7: Generalization on held-out independent benchmark
        c7_inc_pass = c1_inc_pass and c2_inc_pass and c4_inc_pass and c5_inc_pass and c6_inc_pass
        c7_sin_pass = c1_sin_pass and c2_sin_pass and c4_sin_pass and c5_sin_pass and c6_sin_pass

        return {
            "criterion_1_latency": {
                "threshold_ms": 75.0,
                "config_e_incremental_ms": ctrl_inc.mean_latency_ms,
                "config_e_pass": c1_inc_pass,
                "config_f_single_inv_ms": single_inv.mean_latency_ms,
                "config_f_pass": c1_sin_pass,
                "staged_reference_ms": staged_ref.mean_latency_ms,
                "incremental_speedup_vs_staged": round(staged_ref.mean_latency_ms / ctrl_inc.mean_latency_ms, 2) if ctrl_inc.mean_latency_ms > 0 else 1.0,
            },
            "criterion_2_compute_savings": {
                "threshold_pct": 40.0,
                "config_e_node_savings_pct": round(inc_node_savings, 2),
                "config_e_pass": c2_inc_pass,
                "config_f_node_savings_pct": round(sin_node_savings, 2),
                "config_f_pass": c2_sin_pass,
            },
            "criterion_3_soundness_retention": {
                "threshold_pct": -2.0,
                "config_e_point_delta_pct": round(c3_inc_point_delta, 2),
                "config_e_paired_ci95": [round(c3_inc_ci[0], 2), round(c3_inc_ci[1], 2)],
                "config_e_definitive_equivalence": c3_inc_definitive,
                "config_e_point_consistent": c3_inc_consistent,
                "config_e_status": "SATISFIED" if c3_inc_definitive else ("INCONCLUSIVE" if c3_inc_consistent else "FAILED"),
                "config_f_point_delta_pct": round(c3_sin_point_delta, 2),
                "config_f_paired_ci95": [round(c3_sin_ci[0], 2), round(c3_sin_ci[1], 2)],
                "config_f_definitive_equivalence": c3_sin_definitive,
                "config_f_point_consistent": c3_sin_consistent,
                "config_f_status": "SATISFIED" if c3_sin_definitive else ("INCONCLUSIVE" if c3_sin_consistent else "FAILED"),
            },
            "criterion_4_cpl_retention": {
                "threshold_cp": 25.0,
                "config_e_delta_cp": round(c4_inc_cpl_delta, 2),
                "config_e_pass": c4_inc_pass,
                "config_f_delta_cp": round(c4_sin_cpl_delta, 2),
                "config_f_pass": c4_sin_pass,
            },
            "criterion_5_tactical_safety": {
                "threshold_mate_delta_pct": 1.0,
                "config_e_mate_delta_pct": round(c5_inc_mate_delta, 2),
                "config_e_pass": c5_inc_pass,
                "config_f_mate_delta_pct": round(c5_sin_mate_delta, 2),
                "config_f_pass": c5_sin_pass,
            },
            "criterion_6_correctness": {
                "config_e_legal_moves_pct": ctrl_inc.legal_moves_pct,
                "config_e_pass": c6_inc_pass,
                "config_f_legal_moves_pct": single_inv.legal_moves_pct,
                "config_f_pass": c6_sin_pass,
            },
            "criterion_7_generalization": {
                "config_e_pass": c7_inc_pass,
                "config_f_pass": c7_sin_pass,
            },
        }
