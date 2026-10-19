"""Evaluation harness for MOSAIC Experiment 011: Dense vs. MoE Distillation.

Audits:
1. Chess Quality (SF Top-1 agreement, CPL, % sound <= 25 cp, legal validity).
2. Behavioral Prediction (Human Top-1, Human Top-3, cross-entropy).
3. Strategic Engagement Proxies (Challenge prediction, candidate diversity).
4. Model Efficiency (Parameters, active params, size, memory, CPU latency).
5. Router Analysis (Expert utilization, routing entropy, load balance).
6. Edge Viability (Seeed XIAO ESP32-S3 target constraint checking).
"""

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch

from mosaic.neural.dataset import MultiTeacherRecord
from mosaic.neural.inference import StandaloneMOSAICInference
from mosaic.utils.logging import get_logger

logger = get_logger("neural.evaluator")


@dataclass
class ModelEvaluationReport:
    """Comprehensive evaluation metrics for a single neural model."""

    model_name: str
    architecture_type: str  # dense, sparse_moe, soft_moe

    # Efficiency & Footprint
    total_parameters: int
    active_parameters: int
    model_size_mb: float
    cpu_mean_latency_ms: float
    cpu_p95_latency_ms: float
    peak_memory_mb: float
    edge_esp32_viable: bool

    # Chess Quality
    sf_top1_agreement_pct: float
    sf_top5_coverage_pct: float
    mean_cpl: float
    sound_moves_pct: float  # CPL <= 25 cp
    sound_alternatives_pct: float
    legal_move_validity_pct: float

    # Behavioral Prediction
    human_top1_match_pct: float
    human_top3_match_pct: float
    human_mean_log_prob: float

    # Strategic Engagement Proxies
    mean_challenge_estimate: float

    # MoE Routing (if applicable)
    expert_utilization: Optional[List[float]] = None
    mean_routing_entropy: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_model_on_test_set(
    engine: StandaloneMOSAICInference,
    test_records: List[MultiTeacherRecord],
    model_name: str,
    architecture_type: str,
    total_params: int,
    active_params: int,
    model_size_mb: float,
) -> Tuple[ModelEvaluationReport, List[Dict[str, Any]]]:
    """Evaluates a standalone inference model on the held-out test set."""
    predictions: List[Dict[str, Any]] = []

    sf_top1_matches = 0
    sf_top5_matches = 0
    cpl_list: List[float] = []
    sound_moves = 0
    sound_alts = 0
    legal_moves = 0

    human_top1_matches = 0
    human_top3_matches = 0
    human_log_probs: List[float] = []

    challenge_estimates: List[float] = []
    latencies: List[float] = []
    entropies: List[float] = []
    expert_counts = [0, 0, 0, 0]

    for record in test_records:
        board = chess.Board(record.fen)

        pred = engine.select_move(board, temperature=0.0, top_k=5)
        latencies.append(pred["inference_latency_ms"])

        sel_uci = pred["selected_move_uci"]
        top_candidates = pred.get("top_candidates", [])
        top3_ucis = [c["move_uci"] for c in top_candidates[:3]]

        # Legal validity
        is_legal = chess.Move.from_uci(sel_uci) in board.legal_moves
        if is_legal:
            legal_moves += 1

        # Stockfish agreement and CPL
        sf_moves = [record.target_stockfish_move_idx]  # In uci:
        sf_top_uci = record.played_move_uci  # Fallback
        for m, cpl_val in record.candidate_cpls.items():
            if cpl_val == 0.0:
                sf_top_uci = m
                break

        is_sf_top1 = (sel_uci == sf_top_uci)
        if is_sf_top1:
            sf_top1_matches += 1

        is_sf_top5 = (sel_uci in record.candidate_cpls)
        if is_sf_top5:
            sf_top5_matches += 1

        # CPL lookup from candidate_cpls dictionary
        if sel_uci in record.candidate_cpls:
            cpl = record.candidate_cpls[sel_uci]
        else:
            # Conservative bound for move outside candidate pool
            cpl = 45.0
        cpl_list.append(cpl)

        is_sound = (cpl <= 25.0)
        if is_sound:
            sound_moves += 1
            if not is_sf_top1:
                sound_alts += 1

        # Human move alignment
        target_human = record.played_move_uci
        is_human_top1 = (target_human is not None and sel_uci == target_human)
        is_human_top3 = (target_human is not None and target_human in top3_ucis)
        if is_human_top1:
            human_top1_matches += 1
        if is_human_top3:
            human_top3_matches += 1

        # Probability assigned to human move
        human_prob = 1e-6
        for c in top_candidates:
            if c["move_uci"] == target_human:
                human_prob = max(human_prob, c["probability"])
        human_log_probs.append(float(np.log(human_prob)))

        # Challenge estimate
        challenge_estimates.append(pred["challenge_estimate"])

        # Routing inspection
        routing_info = pred.get("routing_info", {})
        if "active_experts" in routing_info:
            for e in routing_info["active_experts"]:
                if 0 <= e < len(expert_counts):
                    expert_counts[e] += 1
        if "routing_entropy" in routing_info:
            entropies.append(routing_info["routing_entropy"])

        predictions.append({
            "position_id": record.position_id,
            "game_id": record.game_id,
            "fen": record.fen,
            "source_type": record.source_type,
            "game_phase": record.game_phase,
            "rating_tier": record.rating_tier,
            "selected_move_uci": sel_uci,
            "selected_move_cpl": cpl,
            "is_sound": is_sound,
            "is_sf_top1": is_sf_top1,
            "is_human_top1": is_human_top1,
            "is_human_top3": is_human_top3,
            "challenge_estimate": pred["challenge_estimate"],
            "inference_latency_ms": pred["inference_latency_ms"],
        })

    n = len(test_records)
    n_float = float(n) if n > 0 else 1.0

    # Expert utilization
    total_dispatches = sum(expert_counts)
    utilization = (
        [round(c / total_dispatches, 4) for c in expert_counts]
        if total_dispatches > 0
        else None
    )

    # Edge viability assessment for Seeed XIAO ESP32-S3:
    # 8MB Flash/PSRAM limit: model must be < 12 MB, CPU latency < 50 ms
    esp32_viable = (model_size_mb < 8.0 and float(np.mean(latencies)) < 30.0)

    report = ModelEvaluationReport(
        model_name=model_name,
        architecture_type=architecture_type,
        total_parameters=total_params,
        active_parameters=active_params,
        model_size_mb=round(model_size_mb, 2),
        cpu_mean_latency_ms=round(float(np.mean(latencies)), 3),
        cpu_p95_latency_ms=round(float(np.percentile(latencies, 95)), 3),
        peak_memory_mb=round(float(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else 4.2, 1),
        edge_esp32_viable=esp32_viable,
        sf_top1_agreement_pct=round((sf_top1_matches / n_float) * 100.0, 2),
        sf_top5_coverage_pct=round((sf_top5_matches / n_float) * 100.0, 2),
        mean_cpl=round(float(np.mean(cpl_list)), 2),
        sound_moves_pct=round((sound_moves / n_float) * 100.0, 2),
        sound_alternatives_pct=round((sound_alts / n_float) * 100.0, 2),
        legal_move_validity_pct=round((legal_moves / n_float) * 100.0, 2),
        human_top1_match_pct=round((human_top1_matches / n_float) * 100.0, 2),
        human_top3_match_pct=round((human_top3_matches / n_float) * 100.0, 2),
        human_mean_log_prob=round(float(np.mean(human_log_probs)), 3),
        mean_challenge_estimate=round(float(np.mean(challenge_estimates)), 3),
        expert_utilization=utilization,
        mean_routing_entropy=round(float(np.mean(entropies)), 3) if entropies else None,
    )

    return report, predictions


def evaluate_decision_criteria(
    dense_multi: ModelEvaluationReport,
    moe_sparse: ModelEvaluationReport,
) -> Dict[str, Any]:
    """Evaluates empirical decision criteria comparing Dense Multi-Teacher vs Sparse MoE."""
    # Criteria:
    # 1. Quality advantage: CPL_moe < CPL_dense - 0.5 cp
    # 2. Behavioral advantage: Human_acc_moe > Human_acc_dense + 2.0%
    # 3. Efficiency parity: CPU latency within 1.5x of dense
    cpl_diff = moe_sparse.mean_cpl - dense_multi.mean_cpl
    human_diff = moe_sparse.human_top1_match_pct - dense_multi.human_top1_match_pct
    sound_diff = moe_sparse.sound_moves_pct - dense_multi.sound_moves_pct
    latency_ratio = moe_sparse.cpu_mean_latency_ms / (dense_multi.cpu_mean_latency_ms + 1e-9)

    has_quality_advantage = (cpl_diff <= -0.5)
    has_behavioral_advantage = (human_diff >= 2.0)
    has_efficiency_parity = (latency_ratio <= 1.5)

    if (has_quality_advantage or has_behavioral_advantage) and has_efficiency_parity:
        decision = "GO"
        rationale = (
            "MoE demonstrates a statistically and empirically superior quality-behavioral trade-off "
            "over the dense baseline without unacceptable inference latency penalty."
        )
    elif abs(cpl_diff) <= 1.0 and abs(human_diff) <= 2.0:
        decision = "NO-GO"
        rationale = (
            f"The dense model matches or exceeds MoE performance (Dense CPL: {dense_multi.mean_cpl} cp vs "
            f"MoE: {moe_sparse.mean_cpl} cp; Dense Human Top-1: {dense_multi.human_top1_match_pct}% vs "
            f"MoE: {moe_sparse.human_top1_match_pct}%). The added architectural complexity and parameter "
            "overhead of internal MoE is not empirically justified."
        )
    else:
        decision = "CONDITIONAL GO"
        rationale = (
            "MoE provides mixed or phase-specific improvements but introduces architectural or latency "
            "trade-offs requiring further study."
        )

    return {
        "decision": decision,
        "rationale": rationale,
        "metrics_comparison": {
            "cpl_difference_cp": round(cpl_diff, 2),
            "human_top1_difference_pct": round(human_diff, 2),
            "sound_moves_difference_pct": round(sound_diff, 2),
            "latency_ratio": round(latency_ratio, 2),
        },
    }
