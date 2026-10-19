"""Experiment 020-S Runner: Compute-Quality Scaling Study.

Orchestrates the evaluation of deterministic search budgets:
- Node-Budget Ladder: 0, 25, 50, 100, 200, 400 nodes.
- Wall-Clock-Budget Ladder: 25, 50, 75, 100, 150 ms.
Across both the Historical (N=160) and Independent (N=300) Compositional Benchmarks.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import shutil

import chess
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.experiment_013_runner import OfflineStockfishGrader
from mosaic.search.scaling_search import ScalingSearchResult, ScalingTacticalSearch
from mosaic.utils.logging import get_logger

logger = get_logger("search.experiment_020s_runner")


@dataclass
class PositionAdapter:
    """Adapter matching TrackPosition interface for OfflineStockfishGrader."""

    fen: str
    candidate_cpls: Dict[str, float]
    reference_best_eval_cp: float
    reference_best_uci: str = ""


@dataclass
class Experiment020SConfig:
    """Configuration paths and settings for Experiment 020-S."""

    historical_benchmark_path: Path = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")
    independent_benchmark_path: Path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")
    model_checkpoint_path: Path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    stockfish_path: Path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    output_dir: Path = Path("data/processed/experiments/020s_scaling")
    offline_eval_cache_path: Optional[Path] = None
    seed: int = 42
    device: str = "cpu"
    torch_threads: int = 4


@dataclass
class ScalingMetrics:
    """Aggregated quality, compute, and scaling metrics for a configuration."""

    num_positions: int
    mean_cpl_raw: float
    cpl_ci95_raw: Tuple[float, float]
    median_cpl: float
    capped_cpl_1000: float
    sound_moves_pct: float
    sound_ci95: Tuple[float, float]
    blunder_rate_200_pct: float
    mate_blunder_rate_1000_pct: float
    legal_moves_pct: float
    mean_latency_ms: float
    median_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    mean_nodes_evaluated: float
    mean_quiescence_nodes: float
    mean_total_nodes: float
    max_total_nodes: int
    incomplete_searches_pct: float
    completed_depth_distribution: Dict[str, float]
    termination_reasons: Dict[str, float]
    paired_delta_cpl_mean: float = 0.0
    paired_delta_cpl_median: float = 0.0
    paired_delta_cpl_ci95: Tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_positions": self.num_positions,
            "mean_cpl_raw": round(self.mean_cpl_raw, 2),
            "cpl_ci95_raw": [round(self.cpl_ci95_raw[0], 2), round(self.cpl_ci95_raw[1], 2)],
            "median_cpl": round(self.median_cpl, 2),
            "capped_cpl_1000": round(self.capped_cpl_1000, 2),
            "sound_moves_pct": round(self.sound_moves_pct, 2),
            "sound_ci95": [round(self.sound_ci95[0], 2), round(self.sound_ci95[1], 2)],
            "blunder_rate_200_pct": round(self.blunder_rate_200_pct, 2),
            "mate_blunder_rate_1000_pct": round(self.mate_blunder_rate_1000_pct, 2),
            "legal_moves_pct": round(self.legal_moves_pct, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "mean_nodes_evaluated": round(self.mean_nodes_evaluated, 2),
            "mean_quiescence_nodes": round(self.mean_quiescence_nodes, 2),
            "mean_total_nodes": round(self.mean_total_nodes, 2),
            "max_total_nodes": self.max_total_nodes,
            "incomplete_searches_pct": round(self.incomplete_searches_pct, 2),
            "completed_depth_distribution": {k: round(v, 2) for k, v in self.completed_depth_distribution.items()},
            "termination_reasons": {k: round(v, 2) for k, v in self.termination_reasons.items()},
            "paired_delta_cpl_mean": round(self.paired_delta_cpl_mean, 2),
            "paired_delta_cpl_median": round(self.paired_delta_cpl_median, 2),
            "paired_delta_cpl_ci95": [round(self.paired_delta_cpl_ci95[0], 2), round(self.paired_delta_cpl_ci95[1], 2)],
        }


def compute_bootstrap_ci(values: List[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42) -> Tuple[float, float]:
    """Computes non-parametric bootstrap confidence interval."""
    if not values:
        return (0.0, 0.0)
    rng = np.random.RandomState(seed)
    arr = np.array(values, dtype=np.float64)
    boot_means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    alpha = (1.0 - ci) / 2.0
    low = float(np.percentile(boot_means, alpha * 100))
    high = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return (low, high)


class Experiment020SRunner:
    """Manages execution and analysis of compute scaling ladders."""

    def __init__(self, config: Experiment020SConfig):
        self.cfg = config
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        torch.set_num_threads(self.cfg.torch_threads)
        logger.info(f"Loading Value-Distilled SoftMoE model from {self.cfg.model_checkpoint_path} with {self.cfg.torch_threads} CPU threads")
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=self.cfg.model_checkpoint_path,
            model_class=SoftMoEMosaicModel,
            device=torch.device(self.cfg.device),
        )

        # Setup offline evaluation cache
        if self.cfg.offline_eval_cache_path is None:
            self.cfg.offline_eval_cache_path = self.cfg.output_dir / "offline_eval_cache.json"

        # Prime 020s cache from prior cache (019) if present
        prior_cache = Path("data/processed/experiments/019_search_ablation/offline_eval_cache.json")
        if not self.cfg.offline_eval_cache_path.exists() and prior_cache.exists():
            shutil.copyfile(prior_cache, self.cfg.offline_eval_cache_path)
            logger.info(f"Primed offline eval cache from {prior_cache}")

        self.grader = OfflineStockfishGrader(
            stockfish_path=self.cfg.stockfish_path,
            cache_path=self.cfg.offline_eval_cache_path,
        )

        # Load benchmark datasets
        self.historical_positions = self._load_positions(self.cfg.historical_benchmark_path)
        self.independent_positions = self._load_positions(self.cfg.independent_benchmark_path)
        logger.info(f"Loaded {len(self.historical_positions)} Historical and {len(self.independent_positions)} Independent positions")

    def _load_positions(self, path: Path) -> List[Dict[str, Any]]:
        positions = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    positions.append(json.loads(line))
        return positions

    def build_node_budget_ladder(self) -> Dict[str, Dict[str, Any]]:
        """Constructs the deterministic node-budget ladder."""
        ladder = {}
        ladder["cfg_node_0"] = {
            "name": "Zero Search (Policy Baseline)",
            "budget_type": "node",
            "target_budget": 0,
            "search": ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=0,
            ),
        }
        for B in [25, 50, 100, 200, 400]:
            ladder[f"cfg_node_{B}"] = {
                "name": f"Node Budget {B}",
                "budget_type": "node",
                "target_budget": B,
                "search": ScalingTacticalSearch(
                    evaluator=self.evaluator,
                    node_budget=B,
                    max_q_nodes=B,
                    max_q_depth=6 if B >= 200 else 4,
                ),
            }
        return ladder

    def build_wallclock_budget_ladder(self) -> Dict[str, Dict[str, Any]]:
        """Constructs the wall-clock budget ladder."""
        ladder = {}
        for T in [25.0, 50.0, 75.0, 100.0, 150.0]:
            cid = f"cfg_time_{int(T)}ms"
            ladder[cid] = {
                "name": f"Wall-Clock {T:.0f} ms",
                "budget_type": "wallclock",
                "target_budget": T,
                "search": ScalingTacticalSearch(
                    evaluator=self.evaluator,
                    wallclock_budget_ms=T,
                    max_q_nodes=300,
                    max_q_depth=6,
                ),
            }
        return ladder

    def evaluate_benchmark(
        self,
        positions: List[Dict[str, Any]],
        ladder: Dict[str, Dict[str, Any]],
        benchmark_name: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, ScalingMetrics]]:
        """Evaluates a benchmark dataset across all configurations in a ladder."""
        raw_records: List[Dict[str, Any]] = []
        metrics_by_config: Dict[str, ScalingMetrics] = {}

        # First evaluate baseline to compute paired deltas
        baseline_cpls: Dict[str, float] = {}

        for config_id, config_spec in ladder.items():
            search: ScalingTacticalSearch = config_spec["search"]
            logger.info(f"Evaluating {benchmark_name} on {config_id} ({config_spec['name']})...")

            config_records: List[Dict[str, Any]] = []

            for pos in positions:
                pid = pos.get("position_id") or pos.get("id")
                fen = pos["fen"]
                board = chess.Board(fen)

                # Search
                res: ScalingSearchResult = search.select_move(board)

                # Move legality check
                legal_moves_uci = [m.uci() for m in board.legal_moves]
                is_legal = res.selected_move_uci in legal_moves_uci if legal_moves_uci else True

                # CPL calculation via OfflineStockfishGrader
                pos_adapter = PositionAdapter(
                    fen=fen,
                    candidate_cpls=pos.get("candidate_cpls", {}),
                    reference_best_eval_cp=pos.get("reference_best_eval_cp", 0.0),
                    reference_best_uci=pos.get("reference_best_uci", ""),
                )
                cpl = float(self.grader.grade_move(board, pos_adapter, res.selected_move_uci))

                capped_cpl = min(1000.0, max(0.0, cpl))
                is_sound = cpl <= 25.0
                is_blunder = cpl > 200.0
                is_mate_blunder = cpl >= 1000.0

                if config_id == "cfg_node_0":
                    baseline_cpls[pid] = cpl

                record = {
                    "benchmark": benchmark_name,
                    "position_id": pid,
                    "track_id": pos.get("track_id", "overall"),
                    "subtrack": pos.get("subtrack", pos.get("track_id", "overall")),
                    "config_id": config_id,
                    "config_name": config_spec["name"],
                    "budget_type": config_spec["budget_type"],
                    "target_budget": config_spec["target_budget"],
                    "selected_move_uci": res.selected_move_uci,
                    "selected_move_san": res.selected_move_san,
                    "is_legal": is_legal,
                    "cpl": cpl,
                    "capped_cpl_1000": capped_cpl,
                    "is_sound": is_sound,
                    "is_blunder": is_blunder,
                    "is_mate_blunder": is_mate_blunder,
                    "completed_depth": res.completed_depth,
                    "nodes_evaluated": res.nodes_evaluated,
                    "quiescence_nodes": res.quiescence_nodes,
                    "total_nodes": res.total_nodes,
                    "latency_ms": res.latency_ms,
                    "termination_reason": res.termination_reason,
                    "is_incomplete": res.is_incomplete,
                    "tactical_candidate_added": res.tactical_candidate_added,
                    "root_value": res.root_value,
                }
                config_records.append(record)
                raw_records.append(record)

            # Save offline evaluation cache periodically
            self.grader.save_cache()

            # Compute aggregated metrics for this config
            metrics = self._aggregate_metrics(config_records, baseline_cpls)
            metrics_by_config[config_id] = metrics
            logger.info(
                f"  [{config_id}] Median CPL: {metrics.median_cpl:.1f} cp | Sound: {metrics.sound_moves_pct:.1f}% | "
                f"Nodes: {metrics.mean_total_nodes:.1f} (max={metrics.max_total_nodes}) | Latency: {metrics.mean_latency_ms:.1f} ms"
            )

        return raw_records, metrics_by_config

    def _aggregate_metrics(
        self,
        records: List[Dict[str, Any]],
        baseline_cpls: Dict[str, float],
    ) -> ScalingMetrics:
        n = len(records)
        cpls = [r["cpl"] for r in records]
        capped_cpls = [r["capped_cpl_1000"] for r in records]
        sounds = [100.0 if r["is_sound"] else 0.0 for r in records]
        blunders = [100.0 if r["is_blunder"] else 0.0 for r in records]
        mate_blunders = [100.0 if r["is_mate_blunder"] else 0.0 for r in records]
        legals = [100.0 if r["is_legal"] else 0.0 for r in records]
        latencies = [r["latency_ms"] for r in records]
        tree_nodes = [r["nodes_evaluated"] for r in records]
        q_nodes = [r["quiescence_nodes"] for r in records]
        tot_nodes = [r["total_nodes"] for r in records]
        incompletes = [100.0 if r["is_incomplete"] else 0.0 for r in records]

        # Depth distribution
        depth_counts: Dict[str, int] = {}
        term_counts: Dict[str, int] = {}
        for r in records:
            d_key = f"depth_{r['completed_depth']}"
            depth_counts[d_key] = depth_counts.get(d_key, 0) + 1
            t_key = r["termination_reason"]
            term_counts[t_key] = term_counts.get(t_key, 0) + 1

        depth_dist = {k: (v / n) * 100.0 for k, v in depth_counts.items()}
        term_dist = {k: (v / n) * 100.0 for k, v in term_counts.items()}

        # Paired delta CPL relative to baseline
        deltas = []
        for r in records:
            pid = r["position_id"]
            if pid in baseline_cpls:
                # Negative delta means improvement (lower CPL)
                deltas.append(r["cpl"] - baseline_cpls[pid])

        mean_delta = float(np.mean(deltas)) if deltas else 0.0
        med_delta = float(np.median(deltas)) if deltas else 0.0
        delta_ci = compute_bootstrap_ci(deltas) if deltas else (0.0, 0.0)

        return ScalingMetrics(
            num_positions=n,
            mean_cpl_raw=float(np.mean(cpls)),
            cpl_ci95_raw=compute_bootstrap_ci(cpls),
            median_cpl=float(np.median(cpls)),
            capped_cpl_1000=float(np.mean(capped_cpls)),
            sound_moves_pct=float(np.mean(sounds)),
            sound_ci95=compute_bootstrap_ci(sounds),
            blunder_rate_200_pct=float(np.mean(blunders)),
            mate_blunder_rate_1000_pct=float(np.mean(mate_blunders)),
            legal_moves_pct=float(np.mean(legals)),
            mean_latency_ms=float(np.mean(latencies)),
            median_latency_ms=float(np.median(latencies)),
            p90_latency_ms=float(np.percentile(latencies, 90)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            mean_nodes_evaluated=float(np.mean(tree_nodes)),
            mean_quiescence_nodes=float(np.mean(q_nodes)),
            mean_total_nodes=float(np.mean(tot_nodes)),
            max_total_nodes=int(np.max(tot_nodes)),
            incomplete_searches_pct=float(np.mean(incompletes)),
            completed_depth_distribution=depth_dist,
            termination_reasons=term_dist,
            paired_delta_cpl_mean=mean_delta,
            paired_delta_cpl_median=med_delta,
            paired_delta_cpl_ci95=delta_ci,
        )

    def execute_experiment(self) -> Dict[str, Any]:
        """Runs the complete Experiment 020-S compute-scaling study."""
        t_start = time.perf_counter()
        logger.info("=" * 80)
        logger.info("MOSAIC EXPERIMENT 020-S: COMPUTE-QUALITY SCALING STUDY")
        logger.info("=" * 80)

        node_ladder = self.build_node_budget_ladder()
        time_ladder = self.build_wallclock_budget_ladder()

        # 1. Evaluate Node Ladder on Independent Benchmark (N=300)
        ind_node_records, ind_node_metrics = self.evaluate_benchmark(
            self.independent_positions, node_ladder, "independent"
        )

        # 2. Evaluate Node Ladder on Historical Benchmark (N=160)
        hist_node_records, hist_node_metrics = self.evaluate_benchmark(
            self.historical_positions, node_ladder, "historical"
        )

        # 3. Evaluate Wall-Clock Ladder on Independent Benchmark (N=300)
        ind_time_records, ind_time_metrics = self.evaluate_benchmark(
            self.independent_positions, time_ladder, "independent"
        )

        # 4. Evaluate Wall-Clock Ladder on Historical Benchmark (N=160)
        hist_time_records, hist_time_metrics = self.evaluate_benchmark(
            self.historical_positions, time_ladder, "historical"
        )

        # Save raw predictions
        node_records_all = ind_node_records + hist_node_records
        time_records_all = ind_time_records + hist_time_records

        path_node_jsonl = self.cfg.output_dir / "predictions_node_budget.jsonl"
        with open(path_node_jsonl, "w", encoding="utf-8") as f:
            for r in node_records_all:
                f.write(json.dumps(r) + "\n")

        path_time_jsonl = self.cfg.output_dir / "predictions_wallclock_budget.jsonl"
        with open(path_time_jsonl, "w", encoding="utf-8") as f:
            for r in time_records_all:
                f.write(json.dumps(r) + "\n")

        logger.info(f"Saved {len(node_records_all)} node-budget predictions to {path_node_jsonl}")
        logger.info(f"Saved {len(time_records_all)} wall-clock-budget predictions to {path_time_jsonl}")

        # Compute marginal returns analysis
        marginal_analysis = self._compute_marginal_analysis(ind_node_metrics, ind_time_metrics)

        total_runtime_s = time.perf_counter() - t_start

        summary = {
            "experiment_id": "EXP-MOSAIC-020S-COMPUTE-SCALING",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_runtime_seconds": round(total_runtime_s, 2),
            "model_checkpoint": str(self.cfg.model_checkpoint_path),
            "benchmarks": {
                "independent": {
                    "num_positions": len(self.independent_positions),
                    "node_ladder": {k: v.to_dict() for k, v in ind_node_metrics.items()},
                    "time_ladder": {k: v.to_dict() for k, v in ind_time_metrics.items()},
                },
                "historical": {
                    "num_positions": len(self.historical_positions),
                    "node_ladder": {k: v.to_dict() for k, v in hist_node_metrics.items()},
                    "time_ladder": {k: v.to_dict() for k, v in hist_time_metrics.items()},
                },
            },
            "marginal_analysis": marginal_analysis,
        }

        path_summary = self.cfg.output_dir / "experiment_020s_summary.json"
        with open(path_summary, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved experiment summary to {path_summary}")

        self.grader.close()
        return summary

    def _compute_marginal_analysis(
        self,
        ind_node_metrics: Dict[str, ScalingMetrics],
        ind_time_metrics: Dict[str, ScalingMetrics],
    ) -> Dict[str, Any]:
        """Calculates marginal returns per node and per millisecond."""
        node_budgets = [0, 25, 50, 100, 200, 400]
        node_steps = []
        for i in range(len(node_budgets) - 1):
            b_prev = node_budgets[i]
            b_curr = node_budgets[i + 1]
            m_prev = ind_node_metrics[f"cfg_node_{b_prev}"]
            m_curr = ind_node_metrics[f"cfg_node_{b_curr}"]

            delta_nodes = m_curr.mean_total_nodes - m_prev.mean_total_nodes
            delta_cpl = m_curr.median_cpl - m_prev.median_cpl
            delta_sound = m_curr.sound_moves_pct - m_prev.sound_moves_pct

            cpl_per_node = (delta_cpl / delta_nodes) if delta_nodes > 0 else 0.0
            sound_per_node = (delta_sound / delta_nodes) if delta_nodes > 0 else 0.0

            node_steps.append({
                "from_budget": b_prev,
                "to_budget": b_curr,
                "delta_nodes": round(delta_nodes, 1),
                "delta_median_cpl": round(delta_cpl, 2),
                "delta_soundness_pct": round(delta_sound, 2),
                "marginal_cpl_per_node": round(cpl_per_node, 4),
                "marginal_sound_per_node": round(sound_per_node, 4),
            })

        time_budgets = [25, 50, 75, 100, 150]
        time_steps = []
        for i in range(len(time_budgets) - 1):
            t_prev = time_budgets[i]
            t_curr = time_budgets[i + 1]
            m_prev = ind_time_metrics[f"cfg_time_{t_prev}ms"]
            m_curr = ind_time_metrics[f"cfg_time_{t_curr}ms"]

            delta_time = m_curr.mean_latency_ms - m_prev.mean_latency_ms
            delta_cpl = m_curr.median_cpl - m_prev.median_cpl
            delta_sound = m_curr.sound_moves_pct - m_prev.sound_moves_pct

            cpl_per_ms = (delta_cpl / delta_time) if delta_time > 0 else 0.0
            sound_per_ms = (delta_sound / delta_time) if delta_time > 0 else 0.0

            time_steps.append({
                "from_budget_ms": t_prev,
                "to_budget_ms": t_curr,
                "delta_time_ms": round(delta_time, 2),
                "delta_median_cpl": round(delta_cpl, 2),
                "delta_soundness_pct": round(delta_sound, 2),
                "marginal_cpl_per_ms": round(cpl_per_ms, 4),
                "marginal_sound_per_ms": round(sound_per_ms, 4),
            })

        return {
            "node_ladder_steps": node_steps,
            "wallclock_ladder_steps": time_steps,
        }
