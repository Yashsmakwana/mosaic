"""Evaluation engine and metrics calculation for MOSAIC MoE routing."""

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.routing.routers import BaseRouter
from mosaic.utils.logging import get_logger

logger = get_logger("routing.evaluator")

# Benchmark latency per specialist in milliseconds (from Exp 009-A profile)
SPECIALIST_LATENCY_MS: Dict[str, float] = {
    "stockfish": 150.0,
    "dragon": 80.0,
    "lc0": 350.0,
    "maia": 450.0,
    "otter": 480.0,
}


@dataclass
class PositionPrediction:
    """Evaluation result for a single position under a given router."""

    position_id: str
    game_id: str
    source_type: str
    game_phase: str
    rating_tier: str
    active_specialists: List[str]
    num_specialists: int
    routing_latency_ms: float
    simulated_compute_ms: float

    # Selected candidate and objective quality
    selected_move: str
    selected_move_cpl: float
    is_sound: bool
    is_sound_alternative: bool  # Non-SF#1 move with CPL <= quality_threshold

    # Human alignment
    human_top1_match: bool
    human_in_routed_top3: bool

    # Routing misses
    had_routing_miss: bool  # Unconsulted specialist had novel sound move or human hit


class MoEEvaluator:
    """Evaluates router policies on quality, compute, human alignment, and engagement."""

    def __init__(
        self,
        quality_threshold: float = 25.0,
        selection_mode: str = "mosaic",
    ):
        self.quality_threshold = quality_threshold
        self.selection_mode = selection_mode

    def select_move(
        self,
        record: PositionRoutingRecord,
        active_specialists: List[str],
    ) -> Tuple[str, float, bool, bool]:
        """Selects a move from the candidate pool formed by the active specialists.

        Returns:
            Tuple of (selected_move, cpl, is_sound, is_sound_alternative).
        """
        # Form candidate pool from active specialists in rank order
        candidate_pool: List[str] = []
        for s in active_specialists:
            for m in record.specialist_moves.get(s, []):
                if m not in candidate_pool:
                    candidate_pool.append(m)

        if not candidate_pool:
            sf_moves = record.specialist_moves.get("stockfish", [])
            candidate_pool = [sf_moves[0]] if sf_moves else ["0000"]

        sf_top1 = record.specialist_moves.get("stockfish", [None])[0]

        # Quality gate: filter candidate moves with CPL <= quality_threshold
        sound_candidates = [
            m for m in candidate_pool if record.move_cpl.get(m, 999.0) <= self.quality_threshold
        ]

        if not sound_candidates:
            # Fallback to lowest CPL available in pool
            best_cand = min(candidate_pool, key=lambda m: record.move_cpl.get(m, 999.0))
            cpl = record.move_cpl.get(best_cand, 999.0)
            return best_cand, cpl, False, False

        # If selection_mode is "stockfish_top1" or only Stockfish is active, prefer Stockfish #1
        if self.selection_mode == "stockfish_top1" or set(active_specialists) == {"stockfish"}:
            if sf_top1 in sound_candidates:
                return sf_top1, record.move_cpl.get(sf_top1, 0.0), True, False
            best_cand = min(sound_candidates, key=lambda m: record.move_cpl.get(m, 999.0))
            cpl = record.move_cpl.get(best_cand, 0.0)
            is_sound_alt = (best_cand != sf_top1)
            return best_cand, cpl, True, is_sound_alt

        # MOSAIC Engagement Selection:
        # Check for sound alternatives recommended by non-Stockfish behavioral/positional specialists
        sound_alternatives = [m for m in sound_candidates if m != sf_top1]

        if sound_alternatives:
            # Score alternatives based on specialist backing:
            def score_cand(m: str) -> float:
                cpl_val = record.move_cpl.get(m, 0.0)
                backing_bonus = 0.0
                if m in record.specialist_moves.get("maia", []):
                    backing_bonus += 0.35
                if m in record.specialist_moves.get("otter", []):
                    backing_bonus += 0.35
                if m in record.specialist_moves.get("lc0", []):
                    backing_bonus += 0.20
                if m in record.specialist_moves.get("dragon", []):
                    backing_bonus += 0.20
                return backing_bonus - (cpl_val / 50.0)

            # Only select alternative if it has positive non-SF specialist backing
            candidates_with_backing = [
                m for m in sound_alternatives
                if any(m in record.specialist_moves.get(s, []) for s in active_specialists if s != "stockfish")
            ]
            if candidates_with_backing:
                best_alt = max(candidates_with_backing, key=score_cand)
                alt_cpl = record.move_cpl.get(best_alt, 0.0)
                return best_alt, alt_cpl, True, True

        # If no sound alternative with specialist backing, select Stockfish #1
        selected = sf_top1 if sf_top1 in sound_candidates else sound_candidates[0]
        cpl = record.move_cpl.get(selected, 0.0)
        return selected, cpl, True, (selected != sf_top1)

    def evaluate(
        self,
        router: BaseRouter,
        records: List[PositionRoutingRecord],
    ) -> Tuple[Dict[str, Any], List[PositionPrediction]]:
        """Evaluates a router across all given positions."""
        predictions: List[PositionPrediction] = []

        total_routing_latency = 0.0
        cpls: List[float] = []
        sound_count = 0
        sound_alt_count = 0
        human_top1_count = 0
        human_top3_count = 0
        routing_misses_count = 0

        specialist_activation_counts: Dict[str, int] = {
            "stockfish": 0,
            "lc0": 0,
            "maia": 0,
            "otter": 0,
            "dragon": 0,
        }

        for r in records:
            t0 = time.perf_counter()
            active = router.route(r)
            routing_lat_ms = (time.perf_counter() - t0) * 1000.0
            total_routing_latency += routing_lat_ms

            for s in active:
                if s in specialist_activation_counts:
                    specialist_activation_counts[s] += 1

            sim_compute_ms = sum(SPECIALIST_LATENCY_MS.get(s, 200.0) for s in active)

            selected_move, cpl, is_sound, is_sound_alt = self.select_move(r, active)
            cpls.append(cpl)

            if is_sound:
                sound_count += 1
            if is_sound_alt:
                sound_alt_count += 1

            # Human alignment check
            played_move = r.played_move_uci
            human_t1 = (played_move is not None and selected_move == played_move)
            if human_t1:
                human_top1_count += 1

            # Check if played_move was in top 3 of any active specialist
            routed_top3_moves: Set[str] = set()
            for s in active:
                routed_top3_moves.update(r.specialist_moves.get(s, [])[:3])

            human_t3 = (played_move is not None and played_move in routed_top3_moves)
            if human_t3:
                human_top3_count += 1

            # Check for routing misses:
            had_miss = False
            unconsulted = [s for s in specialist_activation_counts if s not in active]
            for u in unconsulted:
                u_top3 = r.specialist_moves.get(u, [])[:3]
                # Check for novel sound alternative
                for m in u_top3:
                    if (
                        m not in routed_top3_moves
                        and r.move_cpl.get(m, 999.0) <= self.quality_threshold
                    ):
                        had_miss = True
                        break
                # Check for missed human move
                if (
                    not had_miss
                    and played_move
                    and played_move not in routed_top3_moves
                    and played_move in u_top3
                ):
                    had_miss = True

            if had_miss:
                routing_misses_count += 1

            pred = PositionPrediction(
                position_id=r.position_id,
                game_id=r.game_id,
                source_type=r.source_type,
                game_phase=r.game_phase,
                rating_tier=r.rating_tier,
                active_specialists=active,
                num_specialists=len(active),
                routing_latency_ms=routing_lat_ms,
                simulated_compute_ms=sim_compute_ms,
                selected_move=selected_move,
                selected_move_cpl=cpl,
                is_sound=is_sound,
                is_sound_alternative=is_sound_alt,
                human_top1_match=human_t1,
                human_in_routed_top3=human_t3,
                had_routing_miss=had_miss,
            )
            predictions.append(pred)

        n = len(records)
        mean_cpl = float(np.mean(cpls)) if cpls else 0.0
        pct_sound = (sound_count / n * 100.0) if n > 0 else 0.0
        sound_alt_pct = (sound_alt_count / n * 100.0) if n > 0 else 0.0
        human_top1_pct = (human_top1_count / n * 100.0) if n > 0 else 0.0
        human_top3_pct = (human_top3_count / n * 100.0) if n > 0 else 0.0
        routing_misses_pct = (routing_misses_count / n * 100.0) if n > 0 else 0.0

        mean_active = float(np.mean([p.num_specialists for p in predictions])) if predictions else 0.0
        mean_compute_ms = float(np.mean([p.simulated_compute_ms for p in predictions])) if predictions else 0.0
        mean_routing_latency_ms = (total_routing_latency / n) if n > 0 else 0.0

        # CPL distribution bands
        cpl_arr = np.array(cpls)
        quality_bands = {
            "sound_le_25": int(np.sum(cpl_arr <= 25.0)),
            "inaccuracy_25_75": int(np.sum((cpl_arr > 25.0) & (cpl_arr <= 75.0))),
            "mistake_75_200": int(np.sum((cpl_arr > 75.0) & (cpl_arr <= 200.0))),
            "blunder_gt_200": int(np.sum(cpl_arr > 200.0)),
        }

        # Per-specialist activation percentages
        specialist_activation_pcts = {
            s: round(count / n * 100.0, 1) for s, count in specialist_activation_counts.items()
        }

        summary = {
            "router_name": router.name,
            "is_learned": router.is_learned,
            "sample_size": n,
            "mean_cpl": round(mean_cpl, 2),
            "pct_sound": round(pct_sound, 2),
            "sound_alternative_discovery_pct": round(sound_alt_pct, 2),
            "human_top1_match_pct": round(human_top1_pct, 2),
            "human_top3_match_pct": round(human_top3_pct, 2),
            "mean_specialists_active": round(mean_active, 2),
            "mean_compute_ms": round(mean_compute_ms, 1),
            "mean_routing_latency_ms": round(mean_routing_latency_ms, 4),
            "routing_misses": {
                "count": routing_misses_count,
                "pct": round(routing_misses_pct, 2),
            },
            "quality_bands": quality_bands,
            "specialist_activation_pcts": specialist_activation_pcts,
        }

        return summary, predictions
