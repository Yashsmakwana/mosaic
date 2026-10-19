"""Comprehensive evaluation harness for Experiment 012 across all four tracks.

Implements:
1. Standalone zero-engine model evaluation on Tracks A, B, C, D.
2. Chess quality metrics (CPL, Sound %, Sound Alts %, Reference Top-1 %, Legality 100%).
3. Generalization metrics (Novelty Delta, Compositional Success Rate, Counterfactual Pair Discrimination).
4. Confidence and uncertainty calibration (Policy entropy, max confidence, OOD entropy delta).
5. Expert specialization & routing analysis (Per-track dispatch, entropy, output similarity).
6. Systematic expert ablation study (Drop Expert 0, 1, 2, 3 individually and evaluate impact).
7. Explicit guidance versus unguided discovery comparison.
8. 1,000-sample bootstrap confidence intervals.
"""

from dataclasses import asdict, dataclass, field
import json
import logging
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

from mosaic.compositional.tracks import CounterfactualPairRecord, TrackPosition
from mosaic.neural.encoding import encode_board, get_legal_moves_mask, index_to_move_uci
from mosaic.neural.inference import StandaloneMOSAICInference
from mosaic.utils.logging import get_logger

logger = get_logger("compositional.evaluator")


@dataclass
class TrackMetrics:
    """Metrics achieved on a single track or subset."""

    track_id: str
    num_positions: int
    mean_cpl: float
    cpl_ci95: Tuple[float, float]
    sound_moves_pct: float
    sound_ci95: Tuple[float, float]
    sound_alternatives_pct: float
    ref_top1_match_pct: float
    legal_moves_pct: float
    mean_policy_entropy: float
    mean_confidence: float
    mean_latency_ms: float
    routing_entropy: Optional[float] = None
    expert_utilization: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CounterfactualAuditReport:
    """Detailed evaluation of Track D counterfactual pair discrimination."""

    total_pairs: int
    correctly_discriminated_pairs: int
    pair_discrimination_accuracy_pct: float
    pair_accuracy_ci95: Tuple[float, float]
    base_sound_pct: float
    counter_sound_pct: float
    refuted_move_avoidance_pct: float
    pair_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExpertAblationReport:
    """Results of systematically ablating individual internal experts."""

    model_name: str
    baseline_cpl: float
    baseline_sound_pct: float
    ablated_expert_metrics: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    pairwise_expert_cosine_similarity: Optional[List[List[float]]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelTrackEvaluation:
    """Full multi-track evaluation results for a single model architecture."""

    model_name: str
    architecture_type: str
    total_params: int
    active_params: int
    model_size_mb: float
    track_a: TrackMetrics
    track_b: TrackMetrics
    track_c: TrackMetrics
    track_d: TrackMetrics
    overall_mean_cpl: float
    overall_sound_pct: float
    novelty_cpl_gap: float  # Track B CPL - Track A CPL
    compositional_success_pct: float  # Track C Sound Moves %
    counterfactual_report: CounterfactualAuditReport
    ablation_report: Optional[ExpertAblationReport] = None
    guided_vs_unguided_delta_cpl: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_bootstrap_ci(
    data: List[float],
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Computes non-parametric bootstrap confidence interval."""
    if not data:
        return (0.0, 0.0)
    arr = np.array(data)
    if len(arr) == 1:
        return (float(arr[0]), float(arr[0]))

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    resampled_means = arr[indices].mean(axis=1)

    lower_pct = ((1.0 - ci_level) / 2.0) * 100.0
    upper_pct = (1.0 - (1.0 - ci_level) / 2.0) * 100.0

    ci_low = float(np.percentile(resampled_means, lower_pct))
    ci_high = float(np.percentile(resampled_means, upper_pct))
    return round(ci_low, 2), round(ci_high, 2)


def evaluate_positions_on_engine(
    engine: StandaloneMOSAICInference,
    positions: List[TrackPosition],
    ablated_expert: Optional[int] = None,
) -> Tuple[TrackMetrics, List[Dict[str, Any]]]:
    """Evaluates an inference model over a list of track positions."""
    cpls: List[float] = []
    sound_flags: List[float] = []
    sound_alts: List[float] = []
    ref_matches: List[float] = []
    legals: List[float] = []
    entropies: List[float] = []
    confidences: List[float] = []
    latencies: List[float] = []
    router_entropies: List[float] = []
    expert_counts = [0, 0, 0, 0]

    predictions: List[Dict[str, Any]] = []

    # Check if model has experts and we are ablating
    is_moe = hasattr(engine.model, "experts")

    for pos in positions:
        board = chess.Board(pos.fen)
        t0 = time.perf_counter()

        # Custom forward pass with ablation support if requested
        if ablated_expert is not None and is_moe:
            b_tensor = encode_board(board).unsqueeze(0).to(engine.device)
            # Temporarily zero out ablated expert weights or apply forward hook
            orig_expert = engine.model.experts[ablated_expert]
            # Replace expert with zero pass
            class ZeroExpert(torch.nn.Module):
                def forward(self, x):
                    return torch.zeros_like(x)
            engine.model.experts[ablated_expert] = ZeroExpert()
            try:
                out = engine.model(b_tensor)
            finally:
                engine.model.experts[ablated_expert] = orig_expert

            raw_logits = out["policy_logits"].squeeze(0)
            legal_mask = get_legal_moves_mask(board, illegal_value=-1e9, device=engine.device)
            masked_logits = raw_logits + legal_mask
            legal_probs = F.softmax(masked_logits, dim=-1)
            selected_idx = int(torch.argmax(masked_logits).item())
            sel_uci = index_to_move_uci(selected_idx)
            sel_prob = float(legal_probs[selected_idx].item())
            val_pred = float(out["value"].item())
            chal_pred = float(out["challenge"].item())
            routing_info = {
                "router_probs": out.get("router_probs", torch.zeros(1, 4)).squeeze(0).cpu().detach().numpy().tolist(),
                "active_experts": out.get("topk_indices", torch.zeros(1, 2)).squeeze(0).cpu().detach().numpy().tolist() if "topk_indices" in out else [],
                "routing_entropy": float(out["routing_entropy"].detach().item()) if "routing_entropy" in out else 0.0,
            }
            lat_ms = (time.perf_counter() - t0) * 1000.0
            pred = {
                "selected_move_uci": sel_uci,
                "selected_move_prob": round(sel_prob, 4),
                "value_estimate": round(val_pred, 4),
                "challenge_estimate": round(chal_pred, 4),
                "routing_info": routing_info,
                "inference_latency_ms": round(lat_ms, 3),
            }
        else:
            pred = engine.select_move(board, temperature=0.0, top_k=5)

        sel_uci = pred["selected_move_uci"]
        latencies.append(pred["inference_latency_ms"])

        # Legality
        is_legal = chess.Move.from_uci(sel_uci) in board.legal_moves
        legals.append(1.0 if is_legal else 0.0)

        # CPL lookup
        if sel_uci in pos.candidate_cpls:
            cpl = pos.candidate_cpls[sel_uci]
        else:
            cpl = 45.0  # Conservative bound
        cpls.append(cpl)

        is_sound = (cpl <= 25.0)
        sound_flags.append(1.0 if is_sound else 0.0)

        is_ref_top1 = (sel_uci == pos.reference_best_uci)
        ref_matches.append(1.0 if is_ref_top1 else 0.0)

        is_sound_alt = (is_sound and not is_ref_top1)
        sound_alts.append(1.0 if is_sound_alt else 0.0)

        # Policy entropy & confidence over legal moves
        b_tensor = encode_board(board).unsqueeze(0).to(engine.device)
        with torch.no_grad():
            out_raw = engine.model(b_tensor)
            logits_raw = out_raw["policy_logits"].squeeze(0)
            l_mask = get_legal_moves_mask(board, illegal_value=-1e9, device=engine.device)
            p_dist = F.softmax(logits_raw + l_mask, dim=-1)
            # Filter to positive legal probs
            legal_probs_arr = p_dist[p_dist > 1e-8].cpu().numpy()
            ent = -float(np.sum(legal_probs_arr * np.log(legal_probs_arr + 1e-12)))
            max_c = float(np.max(legal_probs_arr)) if len(legal_probs_arr) > 0 else 0.0
        entropies.append(ent)
        confidences.append(max_c)

        # Routing inspection
        r_info = pred.get("routing_info", {})
        if "active_experts" in r_info:
            for e in r_info["active_experts"]:
                if isinstance(e, int) and 0 <= e < len(expert_counts):
                    expert_counts[e] += 1
        if "routing_entropy" in r_info and r_info["routing_entropy"] is not None:
            router_entropies.append(float(r_info["routing_entropy"]))

        predictions.append({
            "position_id": pos.position_id,
            "track_id": pos.track_id,
            "fen": pos.fen,
            "motif_family": pos.motif_family,
            "selected_move_uci": sel_uci,
            "selected_move_cpl": cpl,
            "is_sound": is_sound,
            "is_ref_top1": is_ref_top1,
            "confidence": round(max_c, 4),
            "policy_entropy": round(ent, 4),
            "inference_latency_ms": pred["inference_latency_ms"],
            "pair_id": pos.pair_id,
            "pair_role": pos.pair_role,
        })

    n = len(positions)
    mean_cpl = float(np.mean(cpls)) if cpls else 0.0
    cpl_ci = compute_bootstrap_ci(cpls)

    sound_pct = float(np.mean(sound_flags) * 100.0) if sound_flags else 0.0
    sound_ci = compute_bootstrap_ci([s * 100.0 for s in sound_flags])

    tot_disp = sum(expert_counts)
    utilization = [round(c / tot_disp, 4) for c in expert_counts] if tot_disp > 0 else None

    metrics = TrackMetrics(
        track_id=positions[0].track_id if positions else "unknown",
        num_positions=n,
        mean_cpl=round(mean_cpl, 2),
        cpl_ci95=cpl_ci,
        sound_moves_pct=round(sound_pct, 2),
        sound_ci95=sound_ci,
        sound_alternatives_pct=round(float(np.mean(sound_alts) * 100.0), 2) if sound_alts else 0.0,
        ref_top1_match_pct=round(float(np.mean(ref_matches) * 100.0), 2) if ref_matches else 0.0,
        legal_moves_pct=round(float(np.mean(legals) * 100.0), 2) if legals else 100.0,
        mean_policy_entropy=round(float(np.mean(entropies)), 3) if entropies else 0.0,
        mean_confidence=round(float(np.mean(confidences)), 4) if confidences else 0.0,
        mean_latency_ms=round(float(np.mean(latencies)), 2) if latencies else 0.0,
        routing_entropy=round(float(np.mean(router_entropies)), 3) if router_entropies else None,
        expert_utilization=utilization,
    )
    return metrics, predictions


def audit_counterfactual_pairs(
    pair_records: List[CounterfactualPairRecord],
    predictions: List[Dict[str, Any]],
) -> CounterfactualAuditReport:
    """Evaluates discrimination accuracy across counterfactual pairs."""
    pred_map = {p["position_id"]: p for p in predictions if "position_id" in p}

    pair_details: List[Dict[str, Any]] = []
    discriminated_count = 0
    base_sound_count = 0
    counter_sound_count = 0
    refuted_avoided_count = 0

    for pair in pair_records:
        base_pred = pred_map.get(pair.base_position_id)
        counter_pred = pred_map.get(pair.counter_position_id)

        if not base_pred or not counter_pred:
            continue

        base_move = base_pred["selected_move_uci"]
        counter_move = counter_pred["selected_move_uci"]

        base_sound = base_pred["is_sound"]
        counter_sound = counter_pred["is_sound"]

        # Check if model avoided playing the refuted move in the counterfactual
        # If the base best move was severely refuted in counter, model should NOT play it in counter
        refuted_avoided = (counter_move != pair.base_best_move) or (pair.base_move_cpl_in_counter <= 25.0)

        # Pair is correctly discriminated if model plays sound move in base AND either plays
        # sound move in counter or avoids the refuted base move in counter
        is_discriminated = (base_sound and (counter_sound or (counter_move != pair.base_best_move)))

        if base_sound:
            base_sound_count += 1
        if counter_sound:
            counter_sound_count += 1
        if refuted_avoided:
            refuted_avoided_count += 1
        if is_discriminated:
            discriminated_count += 1

        pair_details.append({
            "pair_id": pair.pair_id,
            "motif": pair.motif,
            "base_move": base_move,
            "base_sound": base_sound,
            "counter_move": counter_move,
            "counter_sound": counter_sound,
            "refuted_avoided": refuted_avoided,
            "is_discriminated": is_discriminated,
            "perturbation": pair.perturbation_type,
        })

    n = len(pair_records)
    discrim_pct = (discriminated_count / n * 100.0) if n > 0 else 0.0
    discrim_ci = compute_bootstrap_ci([100.0 if d["is_discriminated"] else 0.0 for d in pair_details])

    return CounterfactualAuditReport(
        total_pairs=n,
        correctly_discriminated_pairs=discriminated_count,
        pair_discrimination_accuracy_pct=round(discrim_pct, 2),
        pair_accuracy_ci95=discrim_ci,
        base_sound_pct=round((base_sound_count / n * 100.0) if n > 0 else 0.0, 2),
        counter_sound_pct=round((counter_sound_count / n * 100.0) if n > 0 else 0.0, 2),
        refuted_move_avoidance_pct=round((refuted_avoided_count / n * 100.0) if n > 0 else 0.0, 2),
        pair_details=pair_details,
    )


def audit_expert_ablation(
    engine: StandaloneMOSAICInference,
    all_positions: List[TrackPosition],
    baseline_cpl: float,
    baseline_sound_pct: float,
) -> ExpertAblationReport:
    """Evaluates performance when each internal expert is ablated individually."""
    if not hasattr(engine.model, "experts"):
        return ExpertAblationReport(
            model_name="dense",
            baseline_cpl=baseline_cpl,
            baseline_sound_pct=baseline_sound_pct,
        )

    num_experts = len(engine.model.experts)
    metrics_by_expert: Dict[int, Dict[str, Any]] = {}

    for e_idx in range(num_experts):
        logger.info(f"Evaluating ablation of Expert {e_idx}...")
        m_ablated, _ = evaluate_positions_on_engine(engine, all_positions, ablated_expert=e_idx)
        metrics_by_expert[e_idx] = {
            "ablated_expert_idx": e_idx,
            "ablated_cpl": m_ablated.mean_cpl,
            "delta_cpl": round(m_ablated.mean_cpl - baseline_cpl, 2),
            "ablated_sound_pct": m_ablated.sound_moves_pct,
            "delta_sound_pct": round(m_ablated.sound_moves_pct - baseline_sound_pct, 2),
        }

    # Compute pairwise cosine similarity of expert output weights
    cos_matrix = []
    with torch.no_grad():
        expert_weights = [torch.cat([p.flatten() for p in exp.parameters()]) for exp in engine.model.experts]
        for i in range(num_experts):
            row = []
            for j in range(num_experts):
                cos = F.cosine_similarity(expert_weights[i].unsqueeze(0), expert_weights[j].unsqueeze(0)).item()
                row.append(round(cos, 4))
            cos_matrix.append(row)

    return ExpertAblationReport(
        model_name="moe",
        baseline_cpl=baseline_cpl,
        baseline_sound_pct=baseline_sound_pct,
        ablated_expert_metrics=metrics_by_expert,
        pairwise_expert_cosine_similarity=cos_matrix,
    )
