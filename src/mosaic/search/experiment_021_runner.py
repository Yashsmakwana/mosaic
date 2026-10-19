"""MOSAIC Experiment 021 Runner: Adaptive Search Budget Allocation.

Coordinates:
1. Baseline evaluations: Neural L0, Fixed 25, 50, 100, 200, 400 node budgets.
2. Adaptive Controller evaluations: Controller A (Disagreement), Controller B (Tactical Complexity),
   Controller C (Combined Hierarchical).
3. Dual-benchmark evaluation: Calibration on Historical (N=160), Held-out evaluation on Independent (N=300).
4. Paired uncertainty analysis and preregistered criteria evaluation.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.adaptive_search import (
    AdaptiveSearchResult,
    AdaptiveTacticalSearch,
    BaseAdaptiveController,
    CombinedAdaptiveController,
    DisagreementController,
    TacticalComplexityController,
)
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.experiment_013_runner import OfflineStockfishGrader
from mosaic.search.experiment_020s_runner import PositionAdapter
from mosaic.search.scaling_search import ScalingSearchResult, ScalingTacticalSearch
from mosaic.utils.logging import get_logger

logger = get_logger("search.experiment_021_runner")


@dataclass
class Experiment021Config:
    """Paths and runtime settings for Experiment 021."""

    historical_benchmark_path: Path = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")
    independent_benchmark_path: Path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")
    model_checkpoint_path: Path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    stockfish_path: Path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    output_dir: Path = Path("data/processed/experiments/021_adaptive_search")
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


@dataclass
class AdaptiveBenchmarkMetrics:
    """Summary metrics for an evaluated configuration on a benchmark."""

    num_positions: int
    mean_total_nodes: float
    median_total_nodes: float
    max_total_nodes: int
    mean_quiescence_nodes: float
    mean_latency_ms: float
    median_latency_ms: float
    p90_latency_ms: float
    p95_latency_ms: float
    median_cpl: float
    capped_cpl_1000: float
    sound_moves_pct: float
    sound_ci95: Tuple[float, float]
    blunder_rate_200_pct: float
    mate_blunder_rate_1000_pct: float
    legal_moves_pct: float
    budget_tier_distribution_pct: Dict[str, float]
    stopping_reasons_pct: Dict[str, float]
    paired_vs_100_delta_nodes: float = 0.0
    paired_vs_100_delta_cpl_median: float = 0.0
    paired_vs_100_delta_sound_pct: float = 0.0
    paired_vs_400_delta_nodes: float = 0.0
    paired_vs_400_delta_cpl_median: float = 0.0
    paired_vs_400_delta_sound_pct: float = 0.0
    paired_vs_400_sound_ci95: Tuple[float, float] = (0.0, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_positions": self.num_positions,
            "mean_total_nodes": round(self.mean_total_nodes, 2),
            "median_total_nodes": round(self.median_total_nodes, 2),
            "max_total_nodes": self.max_total_nodes,
            "mean_quiescence_nodes": round(self.mean_quiescence_nodes, 2),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "median_cpl": round(self.median_cpl, 2),
            "capped_cpl_1000": round(self.capped_cpl_1000, 2),
            "sound_moves_pct": round(self.sound_moves_pct, 2),
            "sound_ci95": [round(self.sound_ci95[0], 2), round(self.sound_ci95[1], 2)],
            "blunder_rate_200_pct": round(self.blunder_rate_200_pct, 2),
            "mate_blunder_rate_1000_pct": round(self.mate_blunder_rate_1000_pct, 2),
            "legal_moves_pct": round(self.legal_moves_pct, 2),
            "budget_tier_distribution_pct": {k: round(v, 2) for k, v in self.budget_tier_distribution_pct.items()},
            "stopping_reasons_pct": {k: round(v, 2) for k, v in self.stopping_reasons_pct.items()},
            "paired_vs_100_delta_nodes": round(self.paired_vs_100_delta_nodes, 2),
            "paired_vs_100_delta_cpl_median": round(self.paired_vs_100_delta_cpl_median, 2),
            "paired_vs_100_delta_sound_pct": round(self.paired_vs_100_delta_sound_pct, 2),
            "paired_vs_400_delta_nodes": round(self.paired_vs_400_delta_nodes, 2),
            "paired_vs_400_delta_cpl_median": round(self.paired_vs_400_delta_cpl_median, 2),
            "paired_vs_400_delta_sound_pct": round(self.paired_vs_400_delta_sound_pct, 2),
            "paired_vs_400_sound_ci95": [round(self.paired_vs_400_sound_ci95[0], 2), round(self.paired_vs_400_sound_ci95[1], 2)],
        }


class Experiment021Runner:
    """Coordinates execution, validation, and reporting for Experiment 021."""

    def __init__(self, config: Experiment021Config):
        self.cfg = config
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        torch.set_num_threads(self.cfg.torch_threads)
        logger.info(f"Loading Value-Distilled SoftMoE model from {self.cfg.model_checkpoint_path}")
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=self.cfg.model_checkpoint_path,
            model_class=SoftMoEMosaicModel,
            device=torch.device(self.cfg.device),
        )

        # Setup offline evaluation cache
        if self.cfg.offline_eval_cache_path is None:
            self.cfg.offline_eval_cache_path = self.cfg.output_dir / "offline_eval_cache.json"

        # Prime from 020s / 020 cache if available
        prior_cache = Path("data/processed/experiments/020s_scaling/offline_eval_cache.json")
        if not self.cfg.offline_eval_cache_path.exists() and prior_cache.exists():
            shutil.copyfile(prior_cache, self.cfg.offline_eval_cache_path)
            logger.info(f"Primed offline eval cache from {prior_cache}")

        self.grader = OfflineStockfishGrader(
            stockfish_path=self.cfg.stockfish_path,
            cache_path=self.cfg.offline_eval_cache_path,
        )

        # Load benchmarks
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

    def build_configurations(self) -> Dict[str, Dict[str, Any]]:
        """Constructs all 9 configurations (6 fixed baselines + 3 adaptive controllers)."""
        configs: Dict[str, Dict[str, Any]] = {}

        # 1. Neural L0 Baseline
        configs["cfg_baseline_neural_l0"] = {
            "name": "Neural Baseline L0 (0 Search)",
            "type": "fixed",
            "budget": 0,
            "engine": ScalingTacticalSearch(evaluator=self.evaluator, node_budget=0),
        }

        # 2-6. Fixed Node Budgets (25, 50, 100, 200, 400)
        for B in [25, 50, 100, 200, 400]:
            configs[f"cfg_fixed_node_{B}"] = {
                "name": f"Fixed {B} Nodes",
                "type": "fixed",
                "budget": B,
                "engine": ScalingTacticalSearch(
                    evaluator=self.evaluator,
                    node_budget=B,
                    max_q_nodes=B,
                    max_q_depth=6 if B >= 200 else 4,
                ),
            }

        # 7. Adaptive Controller A: Search Disagreement
        configs["cfg_adaptive_ctrl_A"] = {
            "name": "Adaptive Controller A (Disagreement)",
            "type": "adaptive",
            "controller": DisagreementController(),
            "engine": AdaptiveTacticalSearch(
                evaluator=self.evaluator,
                controller=DisagreementController(),
                clear_cache_per_root=True,
            ),
        }

        # 8. Adaptive Controller B: Tactical Complexity
        configs["cfg_adaptive_ctrl_B"] = {
            "name": "Adaptive Controller B (Tactical Complexity)",
            "type": "adaptive",
            "controller": TacticalComplexityController(),
            "engine": AdaptiveTacticalSearch(
                evaluator=self.evaluator,
                controller=TacticalComplexityController(),
                clear_cache_per_root=True,
            ),
        }

        # 9. Adaptive Controller C: Combined Adaptive
        configs["cfg_adaptive_ctrl_C"] = {
            "name": "Adaptive Controller C (Combined)",
            "type": "adaptive",
            "controller": CombinedAdaptiveController(),
            "engine": AdaptiveTacticalSearch(
                evaluator=self.evaluator,
                controller=CombinedAdaptiveController(),
                clear_cache_per_root=True,
            ),
        }

        return configs

    def evaluate_benchmark(
        self,
        positions: List[Dict[str, Any]],
        configs: Dict[str, Dict[str, Any]],
        benchmark_name: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, AdaptiveBenchmarkMetrics], Dict[str, Dict[str, Any]]]:
        """Runs the entire configuration suite on a benchmark with paired analysis."""
        raw_records: List[Dict[str, Any]] = []
        metrics_by_cfg: Dict[str, AdaptiveBenchmarkMetrics] = {}
        records_by_cfg: Dict[str, List[Dict[str, Any]]] = {}

        for cid, spec in configs.items():
            cname = spec["name"]
            ctype = spec["type"]
            engine = spec["engine"]
            logger.info(f"Evaluating {benchmark_name} ({len(positions)} pos) on [{cid}]: {cname}...")

            cfg_records: List[Dict[str, Any]] = []

            for pos in positions:
                pid = pos.get("position_id") or pos.get("id")
                fen = pos["fen"]
                board = chess.Board(fen)

                # Execute search
                if ctype == "fixed":
                    self.evaluator.clear_cache()
                    res: ScalingSearchResult = engine.select_move(board)
                    alloc_budget = spec["budget"]
                    stop_reason = res.termination_reason
                    exp_steps = 0
                    sig_dict = {}
                else:
                    ares: AdaptiveSearchResult = engine.select_move(board)
                    res = ares  # duck typing for common fields
                    alloc_budget = ares.allocated_budget
                    stop_reason = ares.stopping_reason
                    exp_steps = ares.expansion_steps
                    sig_dict = ares.signals.to_dict()

                # Move legality check
                legal_moves_uci = [m.uci() for m in board.legal_moves]
                is_legal = res.selected_move_uci in legal_moves_uci if legal_moves_uci else True

                # Ground truth CPL via Stockfish grader
                pos_adapter = PositionAdapter(
                    fen=fen,
                    candidate_cpls=pos.get("candidate_cpls", {}),
                    reference_best_eval_cp=pos.get("reference_best_eval_cp", 0.0),
                    reference_best_uci=pos.get("reference_best_uci", ""),
                )
                cpl = float(self.grader.grade_move(board, pos_adapter, res.selected_move_uci))
                capped_cpl = min(1000.0, max(0.0, cpl))
                is_sound = (cpl <= 25.0)
                is_blunder = (cpl > 200.0)
                is_mate_blunder = (cpl >= 1000.0)

                rec = {
                    "benchmark": benchmark_name,
                    "position_id": pid,
                    "track": pos.get("track_id", "overall"),
                    "subtrack": pos.get("subtrack", pos.get("track_id", "overall")),
                    "fen": fen,
                    "config_id": cid,
                    "config_name": cname,
                    "config_type": ctype,
                    "allocated_budget": alloc_budget,
                    "selected_move_uci": res.selected_move_uci,
                    "selected_move_san": res.selected_move_san,
                    "selected_score": res.selected_score,
                    "cpl": cpl,
                    "capped_cpl_1000": capped_cpl,
                    "is_sound": is_sound,
                    "is_blunder": is_blunder,
                    "is_mate_blunder": is_mate_blunder,
                    "is_legal": is_legal,
                    "nodes_evaluated": res.nodes_evaluated,
                    "quiescence_nodes": res.quiescence_nodes,
                    "total_nodes": res.total_nodes,
                    "latency_ms": res.latency_ms,
                    "completed_depth": res.completed_depth,
                    "stopping_reason": stop_reason,
                    "expansion_steps": exp_steps,
                    "is_incomplete": res.is_incomplete,
                    "signals": sig_dict,
                }
                cfg_records.append(rec)
                raw_records.append(rec)

            records_by_cfg[cid] = cfg_records
            self.grader.save_cache()

        # Compute paired metrics against fixed 100 and fixed 400
        recs_100 = {r["position_id"]: r for r in records_by_cfg["cfg_fixed_node_100"]}
        recs_400 = {r["position_id"]: r for r in records_by_cfg["cfg_fixed_node_400"]}

        for cid, cfg_recs in records_by_cfg.items():
            metrics = self._aggregate_metrics(cfg_recs, recs_100, recs_400)
            metrics_by_cfg[cid] = metrics
            logger.info(
                f"  [{cid}] Mean Nodes: {metrics.mean_total_nodes:.1f} | Med CPL: {metrics.median_cpl:.1f} cp | "
                f"Sound: {metrics.sound_moves_pct:.1f}% | Mate: {metrics.mate_blunder_rate_1000_pct:.1f}% | Latency: {metrics.mean_latency_ms:.1f} ms"
            )

        # Compute per-track metrics
        track_metrics = self._aggregate_per_track_metrics(raw_records, benchmark_name)

        return raw_records, metrics_by_cfg, track_metrics

    def _aggregate_metrics(
        self,
        records: List[Dict[str, Any]],
        recs_100: Dict[str, Dict[str, Any]],
        recs_400: Dict[str, Dict[str, Any]],
    ) -> AdaptiveBenchmarkMetrics:
        n = len(records)
        cpls = [r["cpl"] for r in records]
        capped_cpls = [r["capped_cpl_1000"] for r in records]
        sounds = [100.0 if r["is_sound"] else 0.0 for r in records]
        blunders = [100.0 if r["is_blunder"] else 0.0 for r in records]
        mate_blunders = [100.0 if r["is_mate_blunder"] else 0.0 for r in records]
        legals = [100.0 if r["is_legal"] else 0.0 for r in records]
        latencies = [r["latency_ms"] for r in records]
        tot_nodes = [r["total_nodes"] for r in records]
        q_nodes = [r["quiescence_nodes"] for r in records]

        # Tier allocation counts
        tier_counts: Dict[str, int] = {}
        stop_counts: Dict[str, int] = {}
        for r in records:
            b_key = f"tier_{r['allocated_budget']}"
            tier_counts[b_key] = tier_counts.get(b_key, 0) + 1
            s_key = r["stopping_reason"]
            stop_counts[s_key] = stop_counts.get(s_key, 0) + 1

        tier_dist = {k: (v / n) * 100.0 for k, v in tier_counts.items()}
        stop_dist = {k: (v / n) * 100.0 for k, v in stop_counts.items()}

        # Paired deltas vs 100
        delta_nodes_100 = [r["total_nodes"] - recs_100[r["position_id"]]["total_nodes"] for r in records]
        delta_cpls_100 = [r["cpl"] - recs_100[r["position_id"]]["cpl"] for r in records]
        delta_sounds_100 = [
            (100.0 if r["is_sound"] else 0.0) - (100.0 if recs_100[r["position_id"]]["is_sound"] else 0.0)
            for r in records
        ]

        # Paired deltas vs 400
        delta_nodes_400 = [r["total_nodes"] - recs_400[r["position_id"]]["total_nodes"] for r in records]
        delta_cpls_400 = [r["cpl"] - recs_400[r["position_id"]]["cpl"] for r in records]
        delta_sounds_400 = [
            (100.0 if r["is_sound"] else 0.0) - (100.0 if recs_400[r["position_id"]]["is_sound"] else 0.0)
            for r in records
        ]

        return AdaptiveBenchmarkMetrics(
            num_positions=n,
            mean_total_nodes=float(np.mean(tot_nodes)),
            median_total_nodes=float(np.median(tot_nodes)),
            max_total_nodes=int(np.max(tot_nodes)),
            mean_quiescence_nodes=float(np.mean(q_nodes)),
            mean_latency_ms=float(np.mean(latencies)),
            median_latency_ms=float(np.median(latencies)),
            p90_latency_ms=float(np.percentile(latencies, 90)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            median_cpl=float(np.median(cpls)),
            capped_cpl_1000=float(np.mean(capped_cpls)),
            sound_moves_pct=float(np.mean(sounds)),
            sound_ci95=compute_bootstrap_ci(sounds),
            blunder_rate_200_pct=float(np.mean(blunders)),
            mate_blunder_rate_1000_pct=float(np.mean(mate_blunders)),
            legal_moves_pct=float(np.mean(legals)),
            budget_tier_distribution_pct=tier_dist,
            stopping_reasons_pct=stop_dist,
            paired_vs_100_delta_nodes=float(np.mean(delta_nodes_100)),
            paired_vs_100_delta_cpl_median=float(np.median(delta_cpls_100)),
            paired_vs_100_delta_sound_pct=float(np.mean(delta_sounds_100)),
            paired_vs_400_delta_nodes=float(np.mean(delta_nodes_400)),
            paired_vs_400_delta_cpl_median=float(np.median(delta_cpls_400)),
            paired_vs_400_delta_sound_pct=float(np.mean(delta_sounds_400)),
            paired_vs_400_sound_ci95=compute_bootstrap_ci(delta_sounds_400),
        )

    def _aggregate_per_track_metrics(
        self,
        raw_records: List[Dict[str, Any]],
        benchmark_name: str,
    ) -> Dict[str, Dict[str, Any]]:
        """Groups results by track / subtrack."""
        bench_recs = [r for r in raw_records if r["benchmark"] == benchmark_name]
        tracks = sorted(list({r.get("track", "overall") for r in bench_recs}))
        configs = sorted(list({r["config_id"] for r in bench_recs}))

        by_track: Dict[str, Dict[str, Any]] = {}
        for tr in tracks:
            by_track[tr] = {}
            tr_recs = [r for r in bench_recs if r.get("track", "overall") == tr]
            for cid in configs:
                c_recs = [r for r in tr_recs if r["config_id"] == cid]
                if not c_recs:
                    continue
                cpls = [r["cpl"] for r in c_recs]
                sounds = [100.0 if r["is_sound"] else 0.0 for r in c_recs]
                nodes = [r["total_nodes"] for r in c_recs]
                by_track[tr][cid] = {
                    "num_positions": len(c_recs),
                    "mean_nodes": round(float(np.mean(nodes)), 1),
                    "median_cpl": round(float(np.median(cpls)), 1),
                    "sound_moves_pct": round(float(np.mean(sounds)), 1),
                }
        return by_track

    def evaluate_preregistered_criteria(
        self,
        ind_metrics: Dict[str, AdaptiveBenchmarkMetrics],
    ) -> Dict[str, Any]:
        """Evaluates the 7 formal preregistered success criteria for each controller."""
        m_400 = ind_metrics["cfg_fixed_node_400"]
        m_100 = ind_metrics["cfg_fixed_node_100"]

        results = {}
        controllers = ["cfg_adaptive_ctrl_A", "cfg_adaptive_ctrl_B", "cfg_adaptive_ctrl_C"]

        for cid in controllers:
            m = ind_metrics[cid]

            # Criterion 1: Compute savings: >= 40% fewer mean nodes than fixed 400
            # (or <= 60% of m_400.mean_total_nodes)
            node_savings_pct = (1.0 - (m.mean_total_nodes / m_400.mean_total_nodes)) * 100.0
            crit1_pass = node_savings_pct >= 40.0

            # Criterion 2: Quality retention: Median CPL no more than 25 cp worse than fixed 400
            cpl_gap = m.median_cpl - m_400.median_cpl
            crit2_pass = cpl_gap <= 25.0

            # Criterion 3: Soundness retention: No more than 2-percentage-point reduction
            sound_gap = m_400.sound_moves_pct - m.sound_moves_pct
            crit3_pass = sound_gap <= 2.0

            # Criterion 4: Runtime target: Mean latency <= 75 ms
            crit4_pass = m.mean_latency_ms <= 75.0

            # Criterion 5: Tactical safety: No material increase in mate-blunder rate (<= +2.0%)
            mate_gap = m.mate_blunder_rate_1000_pct - m_400.mate_blunder_rate_1000_pct
            crit5_pass = mate_gap <= 2.0

            # Criterion 6: Generalization: Soundness on Independent >= 32.0%
            crit6_pass = m.sound_moves_pct >= 32.0

            # Criterion 7: Correctness: 100% legal moves and zero budget overruns
            crit7_pass = (m.legal_moves_pct == 100.0 and m.max_total_nodes <= 400)

            all_pass = all([crit1_pass, crit2_pass, crit3_pass, crit4_pass, crit5_pass, crit6_pass, crit7_pass])

            results[cid] = {
                "overall_verdict": "PASS" if all_pass else "FAIL",
                "criteria": {
                    "1_compute_savings": {
                        "target": ">= 40% node reduction vs 400 nodes",
                        "observed": f"{node_savings_pct:.1f}% savings ({m.mean_total_nodes:.1f} vs {m_400.mean_total_nodes:.1f} nodes)",
                        "status": "PASS" if crit1_pass else "FAIL",
                    },
                    "2_quality_retention": {
                        "target": "<= +25.0 cp median CPL vs 400 nodes",
                        "observed": f"{cpl_gap:+.1f} cp gap ({m.median_cpl:.1f} vs {m_400.median_cpl:.1f} cp)",
                        "status": "PASS" if crit2_pass else "FAIL",
                    },
                    "3_soundness_retention": {
                        "target": "<= 2.0 percentage-point drop vs 400 nodes",
                        "observed": f"{sound_gap:+.1f}% drop ({m.sound_moves_pct:.1f}% vs {m_400.sound_moves_pct:.1f}%) [CI: {m.paired_vs_400_sound_ci95}]",
                        "status": "PASS" if crit3_pass else "FAIL",
                    },
                    "4_runtime": {
                        "target": "Mean Latency <= 75.0 ms",
                        "observed": f"{m.mean_latency_ms:.1f} ms",
                        "status": "PASS" if crit4_pass else "FAIL",
                    },
                    "5_tactical_safety": {
                        "target": "No material increase in mate-blunder rate (<= +2.0%)",
                        "observed": f"{mate_gap:+.1f}% ({m.mate_blunder_rate_1000_pct:.1f}% vs {m_400.mate_blunder_rate_1000_pct:.1f}%)",
                        "status": "PASS" if crit5_pass else "FAIL",
                    },
                    "6_generalization": {
                        "target": "Generalizes to held-out independent benchmark (>= 32.0% sound)",
                        "observed": f"{m.sound_moves_pct:.1f}%",
                        "status": "PASS" if crit6_pass else "FAIL",
                    },
                    "7_correctness": {
                        "target": "100.0% legal moves and max nodes <= 400",
                        "observed": f"{m.legal_moves_pct:.1f}% legal, max nodes = {m.max_total_nodes}",
                        "status": "PASS" if crit7_pass else "FAIL",
                    },
                },
            }

        return results

    def execute_experiment(self) -> Dict[str, Any]:
        """Executes full Experiment 021 suite."""
        t_start = time.perf_counter()
        logger.info("=" * 80)
        logger.info("MOSAIC EXPERIMENT 021: ADAPTIVE SEARCH BUDGET ALLOCATION")
        logger.info("=" * 80)

        configs = self.build_configurations()

        # 1. Calibration on Historical Benchmark (N=160)
        hist_records, hist_metrics, hist_tracks = self.evaluate_benchmark(
            self.historical_positions, configs, "historical"
        )

        # 2. Final Untouched Evaluation on Independent Benchmark (N=300)
        ind_records, ind_metrics, ind_tracks = self.evaluate_benchmark(
            self.independent_positions, configs, "independent"
        )

        self.grader.close()

        # Save raw predictions
        all_records = hist_records + ind_records
        preds_path = self.cfg.output_dir / "predictions_adaptive_search.jsonl"
        with open(preds_path, "w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r) + "\n")
        logger.info(f"Saved {len(all_records)} predictions to {preds_path}")

        # Evaluate Preregistered Criteria
        criteria_eval = self.evaluate_preregistered_criteria(ind_metrics)

        total_runtime_s = time.perf_counter() - t_start

        summary = {
            "experiment_id": "EXP-MOSAIC-021-ADAPTIVE-SEARCH",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_runtime_seconds": round(total_runtime_s, 2),
            "model_checkpoint": str(self.cfg.model_checkpoint_path),
            "benchmarks": {
                "independent": {
                    "num_positions": len(self.independent_positions),
                    "by_config": {k: v.to_dict() for k, v in ind_metrics.items()},
                    "by_track": ind_tracks,
                },
                "historical": {
                    "num_positions": len(self.historical_positions),
                    "by_config": {k: v.to_dict() for k, v in hist_metrics.items()},
                    "by_track": hist_tracks,
                },
            },
            "preregistered_criteria": criteria_eval,
        }

        summary_path = self.cfg.output_dir / "experiment_021_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        logger.info(f"Saved summary JSON to {summary_path}")

        return summary
