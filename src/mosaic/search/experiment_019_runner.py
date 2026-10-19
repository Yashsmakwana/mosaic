"""Harness and evaluation pipeline for MOSAIC Experiment 019:
Controlled Search Ablation and Distilled-Value Integration.

Evaluates the complete 9-configuration matrix across:
1. Historical Compositional Benchmark (N = 160 positions across Tracks A, B, C, D).
2. Independent Compositional Benchmark (N = 300 positions across multi-motif,
   quiet tactical, sharp forcing, sacrifice refutations, and counterfactual pairs).

The 9 Evaluated Configurations:
1. cfg_baseline_neural_l0: Direct Neural Policy L0 (SoftMoE, 0 search).
2. cfg_2x2_A_tt_off_ext_off: Factorial Cell A (SoftMoE, TT OFF, Check Extension OFF).
3. cfg_2x2_B_tt_on_ext_off: Factorial Cell B (SoftMoE, TT ON, Check Extension OFF, Clean TT).
4. cfg_2x2_C_tt_off_ext_on: Factorial Cell C (SoftMoE, TT OFF, Check Extension ON).
5. cfg_2x2_D_tt_on_ext_on: Factorial Cell D (SoftMoE, TT ON, Check Extension ON, Clean TT).
6. cfg_distill_val_tt_on_ext_on: Value Distilled Model + Best Search (TT ON, Ext ON, Clean TT).
7. cfg_distill_val_tt_off_ext_on: Value Distilled Model + Search Ablation (TT OFF, Ext ON).
8. cfg_distill_val_tt_off_ext_off: Value Distilled Model + Base Search (TT OFF, Ext OFF).
9. cfg_warm_tt_diagnostic: Warm Table Diagnostic (SoftMoE, TT ON, Ext ON, Persistent Table).
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import chess
import numpy as np
import torch

from mosaic.compositional.evaluator import (
    CounterfactualAuditReport,
    audit_counterfactual_pairs,
    compute_bootstrap_ci,
)
from mosaic.compositional.tracks import CounterfactualPairRecord, TrackPosition
from mosaic.neural.encoding import move_uci_to_index
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.experiment_013_runner import OfflineStockfishGrader
from mosaic.search.quiescence import QuiescenceSearch
from mosaic.search.tactical_search import TacticalBoundedSearch, TacticalSearchResult
from mosaic.search.transposition_table import BoundType, TranspositionTable
from mosaic.utils.logging import get_logger

logger = get_logger("search.experiment_019_runner")


@dataclass
class Experiment019Config:
    """Configuration parameters for Experiment 019 execution."""

    historical_benchmark_path: Path = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")
    historical_counterfactual_path: Path = Path("data/processed/experiments/012_compositional_generalization/counterfactual_pairs.json")
    independent_benchmark_path: Path = Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl")
    independent_counterfactual_path: Path = Path("data/processed/experiments/017_tactical_generalization/counterfactual_pairs_017.json")

    base_checkpoint_path: Path = Path("data/processed/experiments/011_dense_vs_moe/checkpoints/moe_soft.pt")
    distill_value_path: Path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")

    stockfish_path: Path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    output_dir: Path = Path("data/processed/experiments/019_search_ablation")
    offline_eval_cache_path: Optional[Path] = None
    prior_cache_path: Optional[Path] = Path("data/processed/experiments/017_tactical_generalization/offline_eval_cache.json")
    seed: int = 42
    device: str = "cpu"


@dataclass
class RobustMetrics:
    """Robust quality, compute, and instrumentation telemetry for a benchmark subset."""

    num_positions: int
    mean_cpl_raw: float
    cpl_ci95_raw: Tuple[float, float]
    median_cpl: float
    capped_cpl_1000: float
    sound_moves_pct: float
    sound_ci95: Tuple[float, float]
    sound_alternatives_pct: float
    ref_top1_match_pct: float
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
    mean_neural_forward_passes: float
    mean_tt_probes: float
    mean_tt_hits: float
    mean_tt_usable_hits: float
    mean_tt_cutoffs: float
    mean_tt_exact_hits: float
    mean_tt_lowerbound_cutoffs: float
    mean_tt_upperbound_cutoffs: float
    mean_evaluations_avoided: float
    mean_check_extensions: float
    level_distribution_pct: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_positions": self.num_positions,
            "mean_cpl_raw": round(self.mean_cpl_raw, 2),
            "cpl_ci95_raw": [round(self.cpl_ci95_raw[0], 2), round(self.cpl_ci95_raw[1], 2)],
            "median_cpl": round(self.median_cpl, 2),
            "capped_cpl_1000": round(self.capped_cpl_1000, 2),
            "sound_moves_pct": round(self.sound_moves_pct, 1),
            "sound_ci95": [round(self.sound_ci95[0], 2), round(self.sound_ci95[1], 2)],
            "sound_alternatives_pct": round(self.sound_alternatives_pct, 1),
            "ref_top1_match_pct": round(self.ref_top1_match_pct, 1),
            "blunder_rate_200_pct": round(self.blunder_rate_200_pct, 1),
            "mate_blunder_rate_1000_pct": round(self.mate_blunder_rate_1000_pct, 1),
            "legal_moves_pct": round(self.legal_moves_pct, 1),
            "mean_latency_ms": round(self.mean_latency_ms, 2),
            "median_latency_ms": round(self.median_latency_ms, 2),
            "p90_latency_ms": round(self.p90_latency_ms, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 2),
            "mean_nodes_evaluated": round(self.mean_nodes_evaluated, 2),
            "mean_quiescence_nodes": round(self.mean_quiescence_nodes, 2),
            "mean_total_nodes": round(self.mean_total_nodes, 2),
            "mean_neural_forward_passes": round(self.mean_neural_forward_passes, 2),
            "mean_tt_probes": round(self.mean_tt_probes, 2),
            "mean_tt_hits": round(self.mean_tt_hits, 2),
            "mean_tt_usable_hits": round(self.mean_tt_usable_hits, 2),
            "mean_tt_cutoffs": round(self.mean_tt_cutoffs, 2),
            "mean_tt_exact_hits": round(self.mean_tt_exact_hits, 2),
            "mean_tt_lowerbound_cutoffs": round(self.mean_tt_lowerbound_cutoffs, 2),
            "mean_tt_upperbound_cutoffs": round(self.mean_tt_upperbound_cutoffs, 2),
            "mean_evaluations_avoided": round(self.mean_evaluations_avoided, 2),
            "mean_check_extensions": round(self.mean_check_extensions, 2),
            "level_distribution_pct": {k: round(v, 1) for k, v in self.level_distribution_pct.items()},
        }


def compute_robust_metrics(records: List[Dict[str, Any]]) -> RobustMetrics:
    """Computes robust summary metrics directly from per-position records."""
    if not records:
        return RobustMetrics(
            num_positions=0, mean_cpl_raw=0.0, cpl_ci95_raw=(0.0, 0.0),
            median_cpl=0.0, capped_cpl_1000=0.0, sound_moves_pct=0.0,
            sound_ci95=(0.0, 0.0), sound_alternatives_pct=0.0, ref_top1_match_pct=0.0,
            blunder_rate_200_pct=0.0, mate_blunder_rate_1000_pct=0.0,
            legal_moves_pct=100.0, mean_latency_ms=0.0, median_latency_ms=0.0,
            p90_latency_ms=0.0, p95_latency_ms=0.0, mean_nodes_evaluated=0.0,
            mean_quiescence_nodes=0.0, mean_total_nodes=0.0, mean_neural_forward_passes=0.0,
            mean_tt_probes=0.0, mean_tt_hits=0.0, mean_tt_usable_hits=0.0, mean_tt_cutoffs=0.0,
            mean_tt_exact_hits=0.0, mean_tt_lowerbound_cutoffs=0.0, mean_tt_upperbound_cutoffs=0.0,
            mean_evaluations_avoided=0.0, mean_check_extensions=0.0,
            level_distribution_pct={"L0": 0.0, "L1": 0.0, "L2": 0.0},
        )

    n = len(records)
    cpls_raw = [r["cpl"] for r in records]
    cpls_capped = [min(r["cpl"], 1000.0) for r in records]
    sounds = [1.0 if r["is_sound"] else 0.0 for r in records]
    sound_alts = [1.0 if r.get("is_sound_alternative", False) else 0.0 for r in records]
    ref_matches = [1.0 if r.get("ref_top1_match", False) else 0.0 for r in records]
    blunders = [1.0 if r["cpl"] > 200.0 else 0.0 for r in records]
    mate_blunders = [1.0 if r["cpl"] >= 1000.0 else 0.0 for r in records]
    legals = [1.0 if r.get("is_legal", True) else 0.0 for r in records]
    latencies = [r["latency_ms"] for r in records]
    nodes = [r["nodes_evaluated"] for r in records]
    q_nodes = [r.get("quiescence_nodes", 0) for r in records]
    total_nodes = [r.get("total_nodes", r["nodes_evaluated"] + r.get("quiescence_nodes", 0)) for r in records]
    n_passes = [r.get("neural_forward_passes", r["nodes_evaluated"]) for r in records]

    tt_probes = [r.get("tt_probes", 0) for r in records]
    tt_hits = [r.get("tt_hits", 0) for r in records]
    tt_usable = [r.get("tt_usable_hits", 0) for r in records]
    tt_cutoffs = [r.get("tt_cutoffs", 0) for r in records]
    tt_exact = [r.get("tt_exact_hits", 0) for r in records]
    tt_lb = [r.get("tt_lowerbound_cutoffs", 0) for r in records]
    tt_ub = [r.get("tt_upperbound_cutoffs", 0) for r in records]
    avoided = [r.get("evaluations_avoided", 0) for r in records]
    check_exts = [r.get("check_extensions_used", 0) for r in records]

    levels = [r.get("level", "L2") for r in records]
    level_counts = {"L0": levels.count("L0"), "L1": levels.count("L1"), "L2": levels.count("L2")}
    level_pcts = {k: (v / n) * 100.0 for k, v in level_counts.items()}

    return RobustMetrics(
        num_positions=n,
        mean_cpl_raw=float(np.mean(cpls_raw)),
        cpl_ci95_raw=compute_bootstrap_ci(cpls_raw),
        median_cpl=float(np.median(cpls_raw)),
        capped_cpl_1000=float(np.mean(cpls_capped)),
        sound_moves_pct=float(np.mean(sounds) * 100.0),
        sound_ci95=compute_bootstrap_ci(sounds),
        sound_alternatives_pct=float(np.mean(sound_alts) * 100.0),
        ref_top1_match_pct=float(np.mean(ref_matches) * 100.0),
        blunder_rate_200_pct=float(np.mean(blunders) * 100.0),
        mate_blunder_rate_1000_pct=float(np.mean(mate_blunders) * 100.0),
        legal_moves_pct=float(np.mean(legals) * 100.0),
        mean_latency_ms=float(np.mean(latencies)),
        median_latency_ms=float(np.median(latencies)),
        p90_latency_ms=float(np.percentile(latencies, 90)),
        p95_latency_ms=float(np.percentile(latencies, 95)),
        mean_nodes_evaluated=float(np.mean(nodes)),
        mean_quiescence_nodes=float(np.mean(q_nodes)),
        mean_total_nodes=float(np.mean(total_nodes)),
        mean_neural_forward_passes=float(np.mean(n_passes)),
        mean_tt_probes=float(np.mean(tt_probes)),
        mean_tt_hits=float(np.mean(tt_hits)),
        mean_tt_usable_hits=float(np.mean(tt_usable)),
        mean_tt_cutoffs=float(np.mean(tt_cutoffs)),
        mean_tt_exact_hits=float(np.mean(tt_exact)),
        mean_tt_lowerbound_cutoffs=float(np.mean(tt_lb)),
        mean_tt_upperbound_cutoffs=float(np.mean(tt_ub)),
        mean_evaluations_avoided=float(np.mean(avoided)),
        mean_check_extensions=float(np.mean(check_exts)),
        level_distribution_pct=level_pcts,
    )


class Experiment019Runner:
    """Coordinates benchmark evaluation, factorial ablation execution, and reporting for Exp 019."""

    def __init__(self, config: Experiment019Config):
        self.cfg = config
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup offline evaluation cache
        if self.cfg.offline_eval_cache_path is None:
            self.cfg.offline_eval_cache_path = self.cfg.output_dir / "offline_eval_cache.json"

        # Prime 019 cache from prior cache if not already present
        if not self.cfg.offline_eval_cache_path.exists() and self.cfg.prior_cache_path and self.cfg.prior_cache_path.exists():
            shutil.copyfile(self.cfg.prior_cache_path, self.cfg.offline_eval_cache_path)
            logger.info(f"Primed offline eval cache from {self.cfg.prior_cache_path}")

        self.grader = OfflineStockfishGrader(
            stockfish_path=self.cfg.stockfish_path,
            cache_path=self.cfg.offline_eval_cache_path,
        )

        logger.info(f"Loading Base SoftMoE checkpoint from {self.cfg.base_checkpoint_path}")
        self.evaluator_base = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=self.cfg.base_checkpoint_path,
            model_class=SoftMoEMosaicModel,
            device=torch.device(self.cfg.device),
        )

        logger.info(f"Loading Value-Distilled checkpoint from {self.cfg.distill_value_path}")
        self.evaluator_val = BatchedNeuralLeafEvaluator.from_checkpoint(
            checkpoint_path=self.cfg.distill_value_path,
            model_class=SoftMoEMosaicModel,
            device=torch.device(self.cfg.device),
        )

        # Transposition Tables: Clean shared instance vs Warm persistent instance
        self.tt_clean = TranspositionTable(max_entries=262144)
        self.tt_warm = TranspositionTable(max_entries=262144)

    def build_configuration_matrix(self) -> Dict[str, Dict[str, Any]]:
        """Instantiates all 9 evaluated configurations."""
        matrix: Dict[str, Dict[str, Any]] = {}

        # 1. Baseline Reference: Direct Neural Policy L0 (0 search)
        matrix["cfg_baseline_neural_l0"] = {
            "name": "Neural Baseline L0 (SoftMoE, 0 search)",
            "group": "baseline",
            "type": "policy_l0",
            "evaluator": self.evaluator_base,
            "description": "Direct policy network prior (greedy argmax, 1 forward pass, 0 search)",
        }

        # 2. Factorial Cell A: TT OFF, Check Extension OFF (Base search with QS checks+captures)
        matrix["cfg_2x2_A_tt_off_ext_off"] = {
            "name": "Factorial Cell A: TT OFF + Check Ext OFF",
            "group": "factorial_2x2",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_base,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=None,
                clear_tt_per_root=True,
                enable_check_extensions=False,
            ),
            "description": "Factorial A: Base search with QS checks+captures, no TT, no check extensions",
        }

        # 3. Factorial Cell B: TT ON, Check Extension OFF (Clean TT)
        matrix["cfg_2x2_B_tt_on_ext_off"] = {
            "name": "Factorial Cell B: TT ON + Check Ext OFF",
            "group": "factorial_2x2",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_base,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=self.tt_clean,
                clear_tt_per_root=True,
                enable_check_extensions=False,
            ),
            "description": "Factorial B: TT enabled (root-isolated clean table), check extensions OFF",
        }

        # 4. Factorial Cell C: TT OFF, Check Extension ON
        matrix["cfg_2x2_C_tt_off_ext_on"] = {
            "name": "Factorial Cell C: TT OFF + Check Ext ON",
            "group": "factorial_2x2",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_base,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=None,
                clear_tt_per_root=True,
                enable_check_extensions=True,
                max_check_extension_plies=2,
            ),
            "description": "Factorial C: Check extensions enabled (+2 plies on checking lines), TT OFF",
        }

        # 5. Factorial Cell D: TT ON, Check Extension ON (Full Exp 018 search with Clean TT)
        matrix["cfg_2x2_D_tt_on_ext_on"] = {
            "name": "Factorial Cell D: TT ON + Check Ext ON (Clean TT)",
            "group": "factorial_2x2",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_base,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=self.tt_clean,
                clear_tt_per_root=True,
                enable_check_extensions=True,
                max_check_extension_plies=2,
            ),
            "description": "Factorial D: Both TT and Check Extensions enabled with clean TT per root position",
        }

        # 6. Distilled-Value + Best Search (TT ON, Ext ON, Clean TT)
        matrix["cfg_distill_val_tt_on_ext_on"] = {
            "name": "Distilled Value: TT ON + Check Ext ON (Clean TT)",
            "group": "distillation",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_val,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=self.tt_clean,
                clear_tt_per_root=True,
                enable_check_extensions=True,
                max_check_extension_plies=2,
            ),
            "description": "Value-distilled model combined with full search (TT ON + Check Ext ON, clean table)",
        }

        # 7. Distilled-Value + Search Ablation (TT OFF, Ext ON)
        matrix["cfg_distill_val_tt_off_ext_on"] = {
            "name": "Distilled Value: TT OFF + Check Ext ON",
            "group": "distillation",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_val,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=None,
                clear_tt_per_root=True,
                enable_check_extensions=True,
                max_check_extension_plies=2,
            ),
            "description": "Value-distilled model with Check Ext ON but TT OFF to isolate search-distillation interaction",
        }

        # 8. Distilled-Value + Base Search (TT OFF, Ext OFF)
        matrix["cfg_distill_val_tt_off_ext_off"] = {
            "name": "Distilled Value: TT OFF + Check Ext OFF",
            "group": "distillation",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_val,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=None,
                clear_tt_per_root=True,
                enable_check_extensions=False,
            ),
            "description": "Value-distilled model in base search (no TT, no extensions) to measure pure value contribution",
        }

        # 9. Warm-Table Diagnostic (Replicating Exp 018 shared warm table across positions)
        matrix["cfg_warm_tt_diagnostic"] = {
            "name": "Warm Table Diagnostic: TT ON + Ext ON (Persistent Table)",
            "group": "diagnostic",
            "type": "full_search",
            "search": TacticalBoundedSearch(
                evaluator=self.evaluator_base,
                max_depth=2,
                beam_width=3,
                branch_k=2,
                max_nodes=30,
                enable_quiescence=True,
                qsearch_include_checks=True,
                max_q_depth=4,
                max_q_nodes=20,
                tactical_leaf_eval=True,
                tactical_eval_weight=0.5,
                expand_tactical_candidates=True,
                max_tactical_candidates=3,
                transposition_table=self.tt_warm,
                clear_tt_per_root=False,  # Persistent warm table!
                enable_check_extensions=True,
                max_check_extension_plies=2,
            ),
            "description": "Diagnostic replicating Exp 018: TT is preserved across all positions without clearing",
        }

        return matrix

    def evaluate_position_with_config(
        self,
        board: chess.Board,
        cfg_id: str,
        cfg_spec: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Evaluates a single board using a specific configuration."""
        cfg_type = cfg_spec["type"]
        t0 = time.perf_counter()

        if cfg_type == "policy_l0":
            evaluator: BatchedNeuralLeafEvaluator = cfg_spec.get("evaluator", self.evaluator_base)
            leaf = evaluator.evaluate(board)
            best_move = leaf.top_moves[0][0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "selected_move_uci": best_move.uci(),
                "selected_move_san": board.san(best_move),
                "selected_score": leaf.value,
                "latency_ms": lat_ms,
                "nodes_evaluated": 1,
                "quiescence_nodes": 0,
                "total_nodes": 1,
                "neural_forward_passes": 1,
                "level": "L0",
                "tt_probes": 0,
                "tt_hits": 0,
                "tt_usable_hits": 0,
                "tt_cutoffs": 0,
                "tt_exact_hits": 0,
                "tt_lowerbound_cutoffs": 0,
                "tt_upperbound_cutoffs": 0,
                "evaluations_avoided": 0,
                "check_extensions_used": 0,
            }

        elif cfg_type == "full_search":
            search_engine: TacticalBoundedSearch = cfg_spec["search"]
            res = search_engine.select_move(board)
            return {
                "selected_move_uci": res.selected_move_uci,
                "selected_move_san": res.selected_move_san,
                "selected_score": res.selected_score,
                "latency_ms": res.latency_ms,
                "nodes_evaluated": res.nodes_evaluated,
                "quiescence_nodes": res.quiescence_nodes,
                "total_nodes": res.total_nodes,
                "neural_forward_passes": res.neural_forward_passes,
                "level": "L2",
                "tt_probes": res.tt_probes,
                "tt_hits": res.tt_hits,
                "tt_usable_hits": res.tt_usable_hits,
                "tt_cutoffs": res.tt_cutoffs,
                "tt_exact_hits": res.tt_exact_hits,
                "tt_lowerbound_cutoffs": res.tt_lowerbound_cutoffs,
                "tt_upperbound_cutoffs": res.tt_upperbound_cutoffs,
                "evaluations_avoided": res.evaluations_avoided,
                "check_extensions_used": res.check_extensions_used,
            }
        else:
            raise ValueError(f"Unknown config type: {cfg_type}")

    def load_positions(self, path: Path) -> List[TrackPosition]:
        """Loads positions from jsonl file into TrackPosition objects."""
        positions = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    pos = TrackPosition(
                        position_id=d["position_id"],
                        track_id=d.get("track_id", d.get("track", "compositional")),
                        fen=d["fen"],
                        turn=d.get("turn", "white"),
                        source_type=d.get("source_type", "synthetic"),
                        game_id=d.get("game_id"),
                        game_phase=d.get("game_phase", "middlegame"),
                        pawn_structure=d.get("pawn_structure", "complex_flexible"),
                        motif_family=d.get("motif_family", d.get("category", "tactical")),
                        compositional_motifs=d.get("compositional_motifs", []),
                        is_counterfactual=d.get("is_counterfactual", False),
                        pair_id=d.get("pair_id"),
                        pair_role=d.get("pair_role"),
                        reference_best_uci=d.get("reference_best_uci", ""),
                        reference_best_eval_cp=d.get("reference_best_eval_cp", 0.0),
                        candidate_cpls=d.get("candidate_cpls", {}),
                        sound_moves=d.get("sound_moves", []),
                        sound_alternatives=d.get("sound_alternatives", []),
                        refutation_moves=d.get("refutation_moves", []),
                        description=d.get("description", ""),
                    )
                    positions.append(pos)
        return positions

    def run_benchmark_suite(
        self,
        benchmark_name: str,
        benchmark_positions_path: Path,
        counterfactual_pairs_path: Optional[Path],
        output_predictions_path: Path,
        configs: Dict[str, Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Optional[Dict[str, CounterfactualAuditReport]]]:
        """Runs the complete configuration matrix on a benchmark dataset."""
        logger.info(f"--- Running Benchmark Suite: {benchmark_name} ({benchmark_positions_path}) ---")

        positions = self.load_positions(benchmark_positions_path)
        n_pos = len(positions)
        logger.info(f"Loaded {n_pos} positions for {benchmark_name}.")

        # If warm TT diagnostic is in configs, clear it once at the start of the whole benchmark run
        if "cfg_warm_tt_diagnostic" in configs:
            self.tt_warm.clear()

        all_records: List[Dict[str, Any]] = []

        for cfg_id, cfg_spec in configs.items():
            cfg_name = cfg_spec["name"]
            logger.info(f"Evaluating {n_pos} positions with [{cfg_id}]: {cfg_name}...")
            t_cfg_start = time.perf_counter()

            for pos in positions:
                fen = pos.fen
                board = chess.Board(fen)

                # Evaluate with configuration
                eval_res = self.evaluate_position_with_config(board, cfg_id, cfg_spec)
                sel_uci = eval_res["selected_move_uci"]

                # Move legality check
                sel_move = chess.Move.from_uci(sel_uci) if sel_uci else None
                is_legal = (sel_move in board.legal_moves) if sel_move else False

                # Offline Stockfish Grading via cached grader
                cpl = self.grader.grade_move(board, pos, sel_uci)
                is_sound = (cpl <= 25.0)
                ref_top1_match = (sel_uci == pos.reference_best_uci)
                is_sound_alt = (is_sound and not ref_top1_match)

                record = {
                    "benchmark": benchmark_name,
                    "position_id": pos.position_id,
                    "track": pos.track_id,
                    "fen": fen,
                    "config_id": cfg_id,
                    "config_name": cfg_name,
                    "selected_move_uci": sel_uci,
                    "selected_move_san": eval_res.get("selected_move_san", ""),
                    "selected_score": eval_res["selected_score"],
                    "latency_ms": eval_res["latency_ms"],
                    "cpl": cpl,
                    "is_sound": is_sound,
                    "is_sound_alternative": is_sound_alt,
                    "ref_top1_match": ref_top1_match,
                    "is_legal": is_legal,
                    "nodes_evaluated": eval_res["nodes_evaluated"],
                    "quiescence_nodes": eval_res["quiescence_nodes"],
                    "total_nodes": eval_res.get("total_nodes", eval_res["nodes_evaluated"] + eval_res["quiescence_nodes"]),
                    "neural_forward_passes": eval_res.get("neural_forward_passes", eval_res["nodes_evaluated"]),
                    "level": eval_res.get("level", "L2"),
                    "tt_probes": eval_res.get("tt_probes", 0),
                    "tt_hits": eval_res.get("tt_hits", 0),
                    "tt_usable_hits": eval_res.get("tt_usable_hits", 0),
                    "tt_cutoffs": eval_res.get("tt_cutoffs", 0),
                    "tt_exact_hits": eval_res.get("tt_exact_hits", 0),
                    "tt_lowerbound_cutoffs": eval_res.get("tt_lowerbound_cutoffs", 0),
                    "tt_upperbound_cutoffs": eval_res.get("tt_upperbound_cutoffs", 0),
                    "evaluations_avoided": eval_res.get("evaluations_avoided", 0),
                    "check_extensions_used": eval_res.get("check_extensions_used", 0),
                }
                all_records.append(record)

            # Save offline evaluation cache periodically
            self.grader.save_cache()
            elapsed_cfg = time.perf_counter() - t_cfg_start
            logger.info(f"Completed [{cfg_id}] in {elapsed_cfg:.2f}s ({elapsed_cfg / n_pos * 1000.0:.2f} ms/pos).")

        # Save all records to JSONL
        output_predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_predictions_path, "w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec) + "\n")
        logger.info(f"Saved {len(all_records)} prediction records to {output_predictions_path}")

        # Compute robust summary metrics per config
        summary_by_config: Dict[str, Dict[str, Any]] = {}
        cf_reports_by_config: Dict[str, CounterfactualAuditReport] = {}

        # Load counterfactual pairs if provided
        cf_pairs_raw: List[Dict[str, Any]] = []
        if counterfactual_pairs_path and counterfactual_pairs_path.exists():
            with open(counterfactual_pairs_path, "r", encoding="utf-8") as f:
                cf_pairs_raw = json.load(f)

        for cfg_id, cfg_spec in configs.items():
            cfg_records = [r for r in all_records if r["config_id"] == cfg_id]
            overall_metrics = compute_robust_metrics(cfg_records)

            # Per-track breakdown
            tracks = sorted(list(set(r["track"] for r in cfg_records)))
            track_metrics: Dict[str, Any] = {}
            for trk in tracks:
                trk_records = [r for r in cfg_records if r["track"] == trk]
                track_metrics[trk] = compute_robust_metrics(trk_records).to_dict()

            # Counterfactual audit directly from evaluated benchmark records
            cf_audit_dict: Dict[str, Any] = {}
            if cf_pairs_raw:
                recs_by_pos = {r["position_id"]: r for r in cfg_records}
                correct_discriminations = 0
                refuted_avoided_count = 0
                total_pairs = 0

                for pair in cf_pairs_raw:
                    pair_id = pair["pair_id"]
                    base_pos_id = pair.get("base_position_id")
                    counter_pos_id = pair.get("counter_position_id")

                    if not base_pos_id or base_pos_id not in recs_by_pos:
                        base_cands = [pid for pid in recs_by_pos if pair_id in pid and ("base" in pid or "_a" in pid)]
                        base_pos_id = base_cands[0] if base_cands else None
                    if not counter_pos_id or counter_pos_id not in recs_by_pos:
                        counter_cands = [pid for pid in recs_by_pos if pair_id in pid and ("counter" in pid or "_b" in pid)]
                        counter_pos_id = counter_cands[0] if counter_cands else None

                    if not base_pos_id or not counter_pos_id or base_pos_id not in recs_by_pos or counter_pos_id not in recs_by_pos:
                        continue

                    r_base = recs_by_pos[base_pos_id]
                    r_counter = recs_by_pos[counter_pos_id]
                    total_pairs += 1

                    m_base = r_base["selected_move_uci"]
                    m_counter = r_counter["selected_move_uci"]
                    base_best = pair.get("base_best_move", pair.get("base_best_move_uci", m_base))
                    base_cpl_in_counter = pair.get("base_move_cpl_in_counter", 9999.0)

                    refuted_avoided = (m_counter != base_best) or (base_cpl_in_counter <= 25.0)
                    is_discrim = r_base["is_sound"] and (r_counter["is_sound"] or (m_counter != base_best))

                    if refuted_avoided:
                        refuted_avoided_count += 1
                    if is_discrim:
                        correct_discriminations += 1

                pair_acc = (correct_discriminations / max(1, total_pairs)) * 100.0
                avoid_rate = (refuted_avoided_count / max(1, total_pairs)) * 100.0
                cf_audit_dict = {
                    "total_pairs": total_pairs,
                    "correct_discriminations": correct_discriminations,
                    "pair_discrimination_accuracy_pct": round(pair_acc, 1),
                    "pair_accuracy_pct": round(pair_acc, 1),
                    "refuted_move_avoidance_pct": round(avoid_rate, 1),
                }

            summary_by_config[cfg_id] = {
                "config_id": cfg_id,
                "config_name": cfg_spec["name"],
                "group": cfg_spec["group"],
                "description": cfg_spec["description"],
                "overall": overall_metrics.to_dict(),
                "tracks": track_metrics,
                "counterfactual": cf_audit_dict,
            }

        return all_records, summary_by_config, None

    def compute_factorial_analysis(
        self,
        summary_by_config: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Performs 2x2 factorial decomposition of search speedup and quality."""
        # Factorial cells: A (0,0), B (1,0), C (0,1), D (1,1)
        # Factor 1: Transposition Table (OFF vs ON)
        # Factor 2: Check Extension (OFF vs ON)
        req_keys = ["cfg_2x2_A_tt_off_ext_off", "cfg_2x2_B_tt_on_ext_off", "cfg_2x2_C_tt_off_ext_on", "cfg_2x2_D_tt_on_ext_on"]
        if not all(k in summary_by_config for k in req_keys):
            return {"status": "skipped", "reason": "Not all factorial cells present"}

        cell_A = summary_by_config["cfg_2x2_A_tt_off_ext_off"]["overall"]
        cell_B = summary_by_config["cfg_2x2_B_tt_on_ext_off"]["overall"]
        cell_C = summary_by_config["cfg_2x2_C_tt_off_ext_on"]["overall"]
        cell_D = summary_by_config["cfg_2x2_D_tt_on_ext_on"]["overall"]

        # Main effects on latency
        lat_tt_main = 0.5 * ((cell_B["mean_latency_ms"] - cell_A["mean_latency_ms"]) + (cell_D["mean_latency_ms"] - cell_C["mean_latency_ms"]))
        lat_ext_main = 0.5 * ((cell_C["mean_latency_ms"] - cell_A["mean_latency_ms"]) + (cell_D["mean_latency_ms"] - cell_B["mean_latency_ms"]))
        lat_interaction = (cell_D["mean_latency_ms"] - cell_C["mean_latency_ms"]) - (cell_B["mean_latency_ms"] - cell_A["mean_latency_ms"])

        # Main effects on total nodes
        nodes_tt_main = 0.5 * ((cell_B["mean_total_nodes"] - cell_A["mean_total_nodes"]) + (cell_D["mean_total_nodes"] - cell_C["mean_total_nodes"]))
        nodes_ext_main = 0.5 * ((cell_C["mean_total_nodes"] - cell_A["mean_total_nodes"]) + (cell_D["mean_total_nodes"] - cell_B["mean_total_nodes"]))
        nodes_interaction = (cell_D["mean_total_nodes"] - cell_C["mean_total_nodes"]) - (cell_B["mean_total_nodes"] - cell_A["mean_total_nodes"])

        # Main effects on quiescence nodes
        qnodes_tt_main = 0.5 * ((cell_B["mean_quiescence_nodes"] - cell_A["mean_quiescence_nodes"]) + (cell_D["mean_quiescence_nodes"] - cell_C["mean_quiescence_nodes"]))
        qnodes_ext_main = 0.5 * ((cell_C["mean_quiescence_nodes"] - cell_A["mean_quiescence_nodes"]) + (cell_D["mean_quiescence_nodes"] - cell_B["mean_quiescence_nodes"]))
        qnodes_interaction = (cell_D["mean_quiescence_nodes"] - cell_C["mean_quiescence_nodes"]) - (cell_B["mean_quiescence_nodes"] - cell_A["mean_quiescence_nodes"])

        # Main effects on soundness
        sound_tt_main = 0.5 * ((cell_B["sound_moves_pct"] - cell_A["sound_moves_pct"]) + (cell_D["sound_moves_pct"] - cell_C["sound_moves_pct"]))
        sound_ext_main = 0.5 * ((cell_C["sound_moves_pct"] - cell_A["sound_moves_pct"]) + (cell_D["sound_moves_pct"] - cell_B["sound_moves_pct"]))
        sound_interaction = (cell_D["sound_moves_pct"] - cell_C["sound_moves_pct"]) - (cell_B["sound_moves_pct"] - cell_A["sound_moves_pct"])

        # Main effects on median CPL
        cpl_tt_main = 0.5 * ((cell_B["median_cpl"] - cell_A["median_cpl"]) + (cell_D["median_cpl"] - cell_C["median_cpl"]))
        cpl_ext_main = 0.5 * ((cell_C["median_cpl"] - cell_A["median_cpl"]) + (cell_D["median_cpl"] - cell_B["median_cpl"]))

        return {
            "status": "computed",
            "cells": {
                "cell_A_base": {"latency": cell_A["mean_latency_ms"], "total_nodes": cell_A["mean_total_nodes"], "q_nodes": cell_A["mean_quiescence_nodes"], "sound": cell_A["sound_moves_pct"], "cpl": cell_A["median_cpl"]},
                "cell_B_tt_only": {"latency": cell_B["mean_latency_ms"], "total_nodes": cell_B["mean_total_nodes"], "q_nodes": cell_B["mean_quiescence_nodes"], "sound": cell_B["sound_moves_pct"], "cpl": cell_B["median_cpl"]},
                "cell_C_ext_only": {"latency": cell_C["mean_latency_ms"], "total_nodes": cell_C["mean_total_nodes"], "q_nodes": cell_C["mean_quiescence_nodes"], "sound": cell_C["sound_moves_pct"], "cpl": cell_C["median_cpl"]},
                "cell_D_tt_and_ext": {"latency": cell_D["mean_latency_ms"], "total_nodes": cell_D["mean_total_nodes"], "q_nodes": cell_D["mean_quiescence_nodes"], "sound": cell_D["sound_moves_pct"], "cpl": cell_D["median_cpl"]},
            },
            "latency": {
                "tt_main_effect_ms": round(lat_tt_main, 2),
                "check_ext_main_effect_ms": round(lat_ext_main, 2),
                "interaction_ms": round(lat_interaction, 2),
            },
            "total_nodes": {
                "tt_main_effect": round(nodes_tt_main, 2),
                "check_ext_main_effect": round(nodes_ext_main, 2),
                "interaction": round(nodes_interaction, 2),
            },
            "quiescence_nodes": {
                "tt_main_effect": round(qnodes_tt_main, 2),
                "check_ext_main_effect": round(qnodes_ext_main, 2),
                "interaction": round(qnodes_interaction, 2),
            },
            "sound_moves_pct": {
                "tt_main_effect_pct": round(sound_tt_main, 2),
                "check_ext_main_effect_pct": round(sound_ext_main, 2),
                "interaction_pct": round(sound_interaction, 2),
            },
            "median_cpl": {
                "tt_main_effect_cp": round(cpl_tt_main, 2),
                "check_ext_main_effect_cp": round(cpl_ext_main, 2),
            },
        }

    def compute_warm_table_diagnostic(
        self,
        summary_by_config: Dict[str, Dict[str, Any]],
        records_clean: List[Dict[str, Any]],
        records_warm: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Quantifies the difference between clean root-isolated TT and persistent warm table."""
        if "cfg_2x2_D_tt_on_ext_on" not in summary_by_config or "cfg_warm_tt_diagnostic" not in summary_by_config:
            return {"status": "skipped"}

        clean_metrics = summary_by_config["cfg_2x2_D_tt_on_ext_on"]["overall"]
        warm_metrics = summary_by_config["cfg_warm_tt_diagnostic"]["overall"]

        # Move agreement rate between clean and warm tables
        clean_moves = {r["position_id"]: r["selected_move_uci"] for r in records_clean if r["config_id"] == "cfg_2x2_D_tt_on_ext_on"}
        warm_moves = {r["position_id"]: r["selected_move_uci"] for r in records_warm if r["config_id"] == "cfg_warm_tt_diagnostic"}

        common_keys = set(clean_moves.keys()).intersection(warm_moves.keys())
        matches = sum(1 for k in common_keys if clean_moves[k] == warm_moves[k])
        agreement_pct = (matches / max(1, len(common_keys))) * 100.0

        return {
            "status": "computed",
            "clean_table": {
                "mean_latency_ms": clean_metrics["mean_latency_ms"],
                "median_cpl": clean_metrics["median_cpl"],
                "sound_moves_pct": clean_metrics["sound_moves_pct"],
                "mean_total_nodes": clean_metrics["mean_total_nodes"],
                "mean_quiescence_nodes": clean_metrics["mean_quiescence_nodes"],
                "mean_tt_hits": clean_metrics["mean_tt_hits"],
                "mean_tt_cutoffs": clean_metrics["mean_tt_cutoffs"],
            },
            "warm_table": {
                "mean_latency_ms": warm_metrics["mean_latency_ms"],
                "median_cpl": warm_metrics["median_cpl"],
                "sound_moves_pct": warm_metrics["sound_moves_pct"],
                "mean_total_nodes": warm_metrics["mean_total_nodes"],
                "mean_quiescence_nodes": warm_metrics["mean_quiescence_nodes"],
                "mean_tt_hits": warm_metrics["mean_tt_hits"],
                "mean_tt_cutoffs": warm_metrics["mean_tt_cutoffs"],
            },
            "deltas_warm_minus_clean": {
                "delta_latency_ms": round(warm_metrics["mean_latency_ms"] - clean_metrics["mean_latency_ms"], 2),
                "delta_total_nodes": round(warm_metrics["mean_total_nodes"] - clean_metrics["mean_total_nodes"], 2),
                "delta_tt_hits": round(warm_metrics["mean_tt_hits"] - clean_metrics["mean_tt_hits"], 2),
                "delta_tt_cutoffs": round(warm_metrics["mean_tt_cutoffs"] - clean_metrics["mean_tt_cutoffs"], 2),
                "delta_median_cpl": round(warm_metrics["median_cpl"] - clean_metrics["median_cpl"], 2),
                "delta_sound_moves_pct": round(warm_metrics["sound_moves_pct"] - clean_metrics["sound_moves_pct"], 2),
            },
            "move_agreement_rate_pct": round(agreement_pct, 2),
            "common_positions_compared": len(common_keys),
        }

    def compute_distilled_value_integration_analysis(
        self,
        summary_by_config: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compares value-distilled model against base model across search configurations."""
        pairs = [
            ("cfg_distill_val_tt_on_ext_on", "cfg_2x2_D_tt_on_ext_on", "Full Search (TT ON + Ext ON)"),
            ("cfg_distill_val_tt_off_ext_on", "cfg_2x2_C_tt_off_ext_on", "Search Ablation (TT OFF + Ext ON)"),
            ("cfg_distill_val_tt_off_ext_off", "cfg_2x2_A_tt_off_ext_off", "Base Search (TT OFF + Ext OFF)"),
        ]

        comparisons: Dict[str, Any] = {}
        for val_key, base_key, label in pairs:
            if val_key in summary_by_config and base_key in summary_by_config:
                v_m = summary_by_config[val_key]["overall"]
                b_m = summary_by_config[base_key]["overall"]
                comparisons[label] = {
                    "val_model": {
                        "sound_pct": v_m["sound_moves_pct"],
                        "median_cpl": v_m["median_cpl"],
                        "capped_cpl": v_m["capped_cpl_1000"],
                        "blunder_pct": v_m["blunder_rate_200_pct"],
                        "mate_blunder_pct": v_m["mate_blunder_rate_1000_pct"],
                        "latency_ms": v_m["mean_latency_ms"],
                    },
                    "base_model": {
                        "sound_pct": b_m["sound_moves_pct"],
                        "median_cpl": b_m["median_cpl"],
                        "capped_cpl": b_m["capped_cpl_1000"],
                        "blunder_pct": b_m["blunder_rate_200_pct"],
                        "mate_blunder_pct": b_m["mate_blunder_rate_1000_pct"],
                        "latency_ms": b_m["mean_latency_ms"],
                    },
                    "delta_val_minus_base": {
                        "sound_pct_delta": round(v_m["sound_moves_pct"] - b_m["sound_moves_pct"], 2),
                        "median_cpl_delta": round(v_m["median_cpl"] - b_m["median_cpl"], 2),
                        "capped_cpl_delta": round(v_m["capped_cpl_1000"] - b_m["capped_cpl_1000"], 2),
                        "blunder_pct_delta": round(v_m["blunder_rate_200_pct"] - b_m["blunder_rate_200_pct"], 2),
                        "mate_blunder_pct_delta": round(v_m["mate_blunder_rate_1000_pct"] - b_m["mate_blunder_rate_1000_pct"], 2),
                        "latency_ms_delta": round(v_m["mean_latency_ms"] - b_m["mean_latency_ms"], 2),
                    },
                }

        return comparisons
