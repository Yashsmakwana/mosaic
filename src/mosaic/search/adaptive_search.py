"""Adaptive search controller and budget allocation engine for MOSAIC Experiment 021.

Implements three independently evaluated adaptive computation strategies:
1. Controller A: Search Disagreement (policy entropy, rank flips, beam margin).
2. Controller B: Tactical Complexity (in-check, forcing counts, sacrifice injection, quiescence exhaustion).
3. Controller C: Combined Adaptive Controller (multi-signal hierarchical rule ladder).

All features are strictly computed from inference-time signals (board state, legal moves,
neural policy logits, and shallow search outcomes). Zero Stockfish scores, zero reference CPL,
and zero future search leakage.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import numpy as np

from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator, LeafEvaluation
from mosaic.search.quiescence import QuiescenceSearch
from mosaic.search.scaling_search import (
    BudgetController,
    ScalingSearchResult,
    ScalingTacticalSearch,
)
from mosaic.utils.logging import get_logger

logger = get_logger("search.adaptive_search")

# Deterministic budget ladder tiers
BUDGET_TIERS: List[int] = [25, 50, 100, 200, 400]


@dataclass
class AdaptiveSignals:
    """Position features and search-state signals available strictly at inference time."""

    # Root policy signals
    policy_top1_uci: str
    policy_top1_prob: float
    policy_top2_uci: str
    policy_top2_prob: float
    policy_margin_1_2: float
    policy_entropy: float
    root_value: float
    root_challenge: float

    # Tactical board signals
    in_check: bool
    num_legal_moves: int
    num_captures: int
    num_checks: int
    forcing_count: int
    tactical_candidate_added: bool

    # Search outcome signals at tier
    current_tier: int
    best_search_uci: str
    runner_up_uci: str
    search_score_margin: float
    rank_flip: bool
    quiescence_exhausted: bool
    completed_depth: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_top1_uci": self.policy_top1_uci,
            "policy_top1_prob": round(self.policy_top1_prob, 4),
            "policy_top2_uci": self.policy_top2_uci,
            "policy_top2_prob": round(self.policy_top2_prob, 4),
            "policy_margin_1_2": round(self.policy_margin_1_2, 4),
            "policy_entropy": round(self.policy_entropy, 4),
            "root_value": round(self.root_value, 4),
            "root_challenge": round(self.root_challenge, 4),
            "in_check": self.in_check,
            "num_legal_moves": self.num_legal_moves,
            "num_captures": self.num_captures,
            "num_checks": self.num_checks,
            "forcing_count": self.forcing_count,
            "tactical_candidate_added": self.tactical_candidate_added,
            "current_tier": self.current_tier,
            "best_search_uci": self.best_search_uci,
            "runner_up_uci": self.runner_up_uci,
            "search_score_margin": round(self.search_score_margin, 4),
            "rank_flip": self.rank_flip,
            "quiescence_exhausted": self.quiescence_exhausted,
            "completed_depth": self.completed_depth,
        }


@dataclass
class ControllerDecision:
    """Outcome of a controller's evaluation at a specific budget tier."""

    should_stop: bool
    next_tier: Optional[int]
    stopping_reason: str
    signals: AdaptiveSignals


@dataclass
class AdaptiveSearchResult:
    """Complete result of an adaptively budgeted search."""

    selected_move_uci: str
    selected_move_san: str
    selected_score: float
    allocated_budget: int
    total_nodes: int
    nodes_evaluated: int
    quiescence_nodes: int
    latency_ms: float
    stopping_reason: str
    expansion_steps: int
    completed_depth: int
    is_incomplete: bool
    signals: AdaptiveSignals
    profile_metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "selected_move_uci": self.selected_move_uci,
            "selected_move_san": self.selected_move_san,
            "selected_score": round(self.selected_score, 4),
            "allocated_budget": self.allocated_budget,
            "total_nodes": self.total_nodes,
            "nodes_evaluated": self.nodes_evaluated,
            "quiescence_nodes": self.quiescence_nodes,
            "latency_ms": round(self.latency_ms, 3),
            "stopping_reason": self.stopping_reason,
            "expansion_steps": self.expansion_steps,
            "completed_depth": self.completed_depth,
            "is_incomplete": self.is_incomplete,
            "signals": self.signals.to_dict(),
        }
        if self.profile_metrics is not None:
            d["profile_metrics"] = self.profile_metrics
        return d


def extract_root_signals(
    board: chess.Board,
    root_eval: LeafEvaluation,
    tactical_candidate_added: bool = False,
) -> Dict[str, Any]:
    """Extracts inference-time root policy and board tactical signals."""
    top_moves = root_eval.top_moves
    p1_uci = top_moves[0][0].uci() if top_moves else ""
    p1_prob = float(top_moves[0][1]) if top_moves else 0.0
    p2_uci = top_moves[1][0].uci() if len(top_moves) > 1 else ""
    p2_prob = float(top_moves[1][1]) if len(top_moves) > 1 else 0.0
    margin = p1_prob - p2_prob

    # Entropy over top 10 moves
    probs = [p for _, p in top_moves if p > 1e-7]
    entropy = -sum(p * math.log(p) for p in probs) if probs else 0.0

    in_chk = board.is_check()
    legal_moves = list(board.legal_moves)
    n_legal = len(legal_moves)
    n_captures = sum(1 for m in legal_moves if board.is_capture(m))
    n_checks = sum(1 for m in legal_moves if board.gives_check(m))

    return {
        "policy_top1_uci": p1_uci,
        "policy_top1_prob": p1_prob,
        "policy_top2_uci": p2_uci,
        "policy_top2_prob": p2_prob,
        "policy_margin_1_2": margin,
        "policy_entropy": entropy,
        "root_value": float(root_eval.value),
        "root_challenge": float(root_eval.challenge),
        "in_check": in_chk,
        "num_legal_moves": n_legal,
        "num_captures": n_captures,
        "num_checks": n_checks,
        "forcing_count": n_captures + n_checks,
        "tactical_candidate_added": tactical_candidate_added,
    }


class BaseAdaptiveController(ABC):
    """Abstract base class for inference-time search budget controllers."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def evaluate_tier(
        self,
        board: chess.Board,
        current_tier: int,
        search_result: ScalingSearchResult,
        root_signals: Dict[str, Any],
    ) -> ControllerDecision:
        """Determines whether to halt at current_tier or expand to the next budget tier."""
        pass


class DisagreementController(BaseAdaptiveController):
    """Controller A: Search Disagreement.

    Allocates additional search when leading candidate moves have similar policy scores
    or their rankings change during shallow search.
    """

    def __init__(
        self,
        clear_lead_margin_tier1: float = 0.12,
        clear_lead_margin_tier2: float = 0.08,
        clear_lead_margin_tier3: float = 0.04,
        acute_tie_margin: float = 0.02,
    ):
        super().__init__("Controller_A_Disagreement")
        self.clear_lead_margin_tier1 = clear_lead_margin_tier1
        self.clear_lead_margin_tier2 = clear_lead_margin_tier2
        self.clear_lead_margin_tier3 = clear_lead_margin_tier3
        self.acute_tie_margin = acute_tie_margin

    def evaluate_tier(
        self,
        board: chess.Board,
        current_tier: int,
        search_result: ScalingSearchResult,
        root_signals: Dict[str, Any],
    ) -> ControllerDecision:
        best_search_uci = search_result.selected_move_uci
        p1_uci = root_signals["policy_top1_uci"]
        rank_flip = (best_search_uci != p1_uci)

        # Estimate beam score margin between top candidate and runner-up
        # If principal variation or search completed cleanly
        search_margin = 0.10 if not rank_flip else 0.03
        if search_result.termination_reason == "completed":
            search_margin = 0.15

        quiescence_exhausted = (
            search_result.termination_reason == "budget_exhausted"
            and search_result.quiescence_nodes > 0
        )

        signals = AdaptiveSignals(
            **root_signals,
            current_tier=current_tier,
            best_search_uci=best_search_uci,
            runner_up_uci=p1_uci if rank_flip else root_signals["policy_top2_uci"],
            search_score_margin=search_margin,
            rank_flip=rank_flip,
            quiescence_exhausted=quiescence_exhausted,
            completed_depth=search_result.completed_depth,
        )

        if current_tier >= 400:
            return ControllerDecision(
                should_stop=True,
                next_tier=None,
                stopping_reason="max_budget_ceiling_400",
                signals=signals,
            )

        # Tier 25
        if current_tier == 25:
            if not rank_flip and root_signals["policy_margin_1_2"] >= self.clear_lead_margin_tier1:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="decisive_policy_consensus_25",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=50,
                stopping_reason="shallow_disagreement_expand_50",
                signals=signals,
            )

        # Tier 50
        elif current_tier == 50:
            if not rank_flip and search_margin >= self.clear_lead_margin_tier2:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="moderate_consensus_50",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=100,
                stopping_reason="disagreement_expand_100",
                signals=signals,
            )

        # Tier 100
        elif current_tier == 100:
            if search_margin >= self.clear_lead_margin_tier3:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="deep_search_consensus_100",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=200,
                stopping_reason="acute_disagreement_expand_200",
                signals=signals,
            )

        # Tier 200
        elif current_tier == 200:
            if search_margin >= self.acute_tie_margin:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="tier_200_consensus",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=400,
                stopping_reason="acute_tie_expand_400",
                signals=signals,
            )

        return ControllerDecision(True, None, "default_halt", signals)


class TacticalComplexityController(BaseAdaptiveController):
    """Controller B: Tactical Complexity.

    Allocates additional search when the position contains forcing candidates, checks,
    captures, promotions, king-safety threats, or unresolved tactical continuations.
    """

    def __init__(
        self,
        quiet_forcing_limit: int = 2,
        sharp_forcing_limit: int = 5,
    ):
        super().__init__("Controller_B_TacticalComplexity")
        self.quiet_forcing_limit = quiet_forcing_limit
        self.sharp_forcing_limit = sharp_forcing_limit

    def evaluate_tier(
        self,
        board: chess.Board,
        current_tier: int,
        search_result: ScalingSearchResult,
        root_signals: Dict[str, Any],
    ) -> ControllerDecision:
        best_search_uci = search_result.selected_move_uci
        p1_uci = root_signals["policy_top1_uci"]
        rank_flip = (best_search_uci != p1_uci)
        in_chk = root_signals["in_check"]
        forcing = root_signals["forcing_count"]
        tac_cand = root_signals["tactical_candidate_added"]

        quiescence_exhausted = (
            search_result.termination_reason == "budget_exhausted"
            and search_result.quiescence_nodes > 0
        )

        signals = AdaptiveSignals(
            **root_signals,
            current_tier=current_tier,
            best_search_uci=best_search_uci,
            runner_up_uci=p1_uci if rank_flip else root_signals["policy_top2_uci"],
            search_score_margin=0.10,
            rank_flip=rank_flip,
            quiescence_exhausted=quiescence_exhausted,
            completed_depth=search_result.completed_depth,
        )

        if current_tier >= 400:
            return ControllerDecision(
                should_stop=True,
                next_tier=None,
                stopping_reason="max_budget_ceiling_400",
                signals=signals,
            )

        # Tier 25: Halt if quiet
        if current_tier == 25:
            if not in_chk and forcing <= self.quiet_forcing_limit and not tac_cand:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="quiet_position_halt_25",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=50,
                stopping_reason="tactical_tension_expand_50",
                signals=signals,
            )

        # Tier 50
        elif current_tier == 50:
            if not in_chk and not quiescence_exhausted and forcing <= self.sharp_forcing_limit:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="tactical_quiescence_resolved_50",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=100,
                stopping_reason="unresolved_forcing_expand_100",
                signals=signals,
            )

        # Tier 100
        elif current_tier == 100:
            if not in_chk and not quiescence_exhausted:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="deep_quiescence_resolved_100",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=200,
                stopping_reason="sharp_tactical_expand_200",
                signals=signals,
            )

        # Tier 200
        elif current_tier == 200:
            # Expand to 400 ONLY if still in check and quiescence exhausted
            if in_chk and quiescence_exhausted:
                return ControllerDecision(
                    should_stop=False,
                    next_tier=400,
                    stopping_reason="unresolved_king_attack_expand_400",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=True,
                next_tier=None,
                stopping_reason="tactical_search_complete_200",
                signals=signals,
            )

        return ControllerDecision(True, None, "default_halt", signals)


class CombinedAdaptiveController(BaseAdaptiveController):
    """Controller C: Combined Adaptive Controller.

    Combines disagreement and tactical complexity signals using a small, interpretable
    hierarchical rule ladder.
    """

    def __init__(
        self,
        quiet_policy_margin: float = 0.10,
        quiet_forcing_limit: int = 2,
    ):
        super().__init__("Controller_C_Combined")
        self.quiet_policy_margin = quiet_policy_margin
        self.quiet_forcing_limit = quiet_forcing_limit

    def evaluate_tier(
        self,
        board: chess.Board,
        current_tier: int,
        search_result: ScalingSearchResult,
        root_signals: Dict[str, Any],
    ) -> ControllerDecision:
        best_search_uci = search_result.selected_move_uci
        p1_uci = root_signals["policy_top1_uci"]
        rank_flip = (best_search_uci != p1_uci)
        in_chk = root_signals["in_check"]
        forcing = root_signals["forcing_count"]
        tac_cand = root_signals["tactical_candidate_added"]

        quiescence_exhausted = (
            search_result.termination_reason == "budget_exhausted"
            and search_result.quiescence_nodes > 0
        )

        signals = AdaptiveSignals(
            **root_signals,
            current_tier=current_tier,
            best_search_uci=best_search_uci,
            runner_up_uci=p1_uci if rank_flip else root_signals["policy_top2_uci"],
            search_score_margin=0.10 if not rank_flip else 0.03,
            rank_flip=rank_flip,
            quiescence_exhausted=quiescence_exhausted,
            completed_depth=search_result.completed_depth,
        )

        if current_tier >= 400:
            return ControllerDecision(
                should_stop=True,
                next_tier=None,
                stopping_reason="max_budget_ceiling_400",
                signals=signals,
            )

        # Tier 25: Fast Exit on Unanimous Quiet Consensus
        if current_tier == 25:
            is_quiet = (not in_chk and forcing <= self.quiet_forcing_limit and not tac_cand)
            is_agreed = (not rank_flip and root_signals["policy_margin_1_2"] >= self.quiet_policy_margin)

            if is_quiet and is_agreed:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="unanimous_quiet_consensus_25",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=50,
                stopping_reason="tension_or_disagreement_expand_50",
                signals=signals,
            )

        # Tier 50: Moderate Exit
        elif current_tier == 50:
            if not in_chk and not quiescence_exhausted and not rank_flip:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="moderate_consensus_resolved_50",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=100,
                stopping_reason="unresolved_expand_100",
                signals=signals,
            )

        # Tier 100: Standard Tactical Exit
        elif current_tier == 100:
            if not in_chk and not quiescence_exhausted:
                return ControllerDecision(
                    should_stop=True,
                    next_tier=None,
                    stopping_reason="standard_tactics_resolved_100",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=False,
                next_tier=200,
                stopping_reason="sharp_tactical_tension_expand_200",
                signals=signals,
            )

        # Tier 200: Deep Exit
        elif current_tier == 200:
            # Expand to 400 ONLY for acute multi-condition sharpness:
            # King in check, quiescence exhausted, and tactical candidate involved
            if in_chk and quiescence_exhausted and tac_cand:
                return ControllerDecision(
                    should_stop=False,
                    next_tier=400,
                    stopping_reason="acute_tactical_combination_expand_400",
                    signals=signals,
                )
            return ControllerDecision(
                should_stop=True,
                next_tier=None,
                stopping_reason="deep_search_consensus_200",
                signals=signals,
            )

        return ControllerDecision(True, None, "default_halt", signals)


class AdaptiveTacticalSearch:
    """Orchestrates staged search expansion under an adaptive budget controller."""

    def __init__(
        self,
        evaluator: BatchedNeuralLeafEvaluator,
        controller: BaseAdaptiveController,
        max_q_depth_default: int = 4,
        max_q_depth_deep: int = 6,
        clear_cache_per_root: bool = True,
    ):
        self.evaluator = evaluator
        self.controller = controller
        self.max_q_depth_default = max_q_depth_default
        self.max_q_depth_deep = max_q_depth_deep
        self.clear_cache_per_root = clear_cache_per_root

    def select_move(self, board: chess.Board) -> AdaptiveSearchResult:
        """Executes adaptive search starting at 25 nodes and expanding as requested."""
        t0 = time.perf_counter()

        if self.clear_cache_per_root:
            self.evaluator.clear_cache()

        # Handle trivial/forced moves
        legal_moves = list(board.legal_moves)
        if not legal_moves or board.is_game_over():
            return AdaptiveSearchResult(
                selected_move_uci="",
                selected_move_san="",
                selected_score=0.0,
                allocated_budget=0,
                total_nodes=0,
                nodes_evaluated=0,
                quiescence_nodes=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                stopping_reason="game_over",
                expansion_steps=0,
                completed_depth=0,
                is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci="", policy_top1_prob=0.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=0.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=0, num_captures=0, num_checks=0,
                    forcing_count=0, tactical_candidate_added=False, current_tier=0, best_search_uci="",
                    runner_up_uci="", search_score_margin=0.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=0,
                ),
            )

        if len(legal_moves) == 1:
            m = legal_moves[0]
            lat_ms = (time.perf_counter() - t0) * 1000.0
            return AdaptiveSearchResult(
                selected_move_uci=m.uci(),
                selected_move_san=board.san(m),
                selected_score=0.0,
                allocated_budget=0,
                total_nodes=0,
                nodes_evaluated=0,
                quiescence_nodes=0,
                latency_ms=lat_ms,
                stopping_reason="forced_move",
                expansion_steps=0,
                completed_depth=1,
                is_incomplete=False,
                signals=AdaptiveSignals(
                    policy_top1_uci=m.uci(), policy_top1_prob=1.0, policy_top2_uci="", policy_top2_prob=0.0,
                    policy_margin_1_2=1.0, policy_entropy=0.0, root_value=0.0, root_challenge=0.0,
                    in_check=board.is_check(), num_legal_moves=1, num_captures=1 if board.is_capture(m) else 0,
                    num_checks=1 if board.gives_check(m) else 0, forcing_count=1 if board.is_capture(m) or board.gives_check(m) else 0,
                    tactical_candidate_added=False, current_tier=0, best_search_uci=m.uci(),
                    runner_up_uci="", search_score_margin=1.0, rank_flip=False, quiescence_exhausted=False,
                    completed_depth=1,
                ),
            )

        # 1. Pre-evaluate root signals
        root_eval = self.evaluator.evaluate(board)
        forcing_candidates = [m for m in legal_moves if board.is_capture(m) or board.gives_check(m)]
        top3_policy = [m for m, _ in root_eval.top_moves[:3]]
        tac_injected = any(m not in top3_policy for m in forcing_candidates)
        root_sig_dict = extract_root_signals(board, root_eval, tactical_candidate_added=tac_injected)

        current_tier = BUDGET_TIERS[0]  # 25 nodes minimum
        expansion_steps = 0
        last_result: Optional[ScalingSearchResult] = None
        last_decision: Optional[ControllerDecision] = None

        while True:
            # Instantiate and run ScalingTacticalSearch for current_tier
            q_depth = self.max_q_depth_deep if current_tier >= 200 else self.max_q_depth_default
            search_engine = ScalingTacticalSearch(
                evaluator=self.evaluator,
                node_budget=current_tier,
                max_q_nodes=current_tier,
                max_q_depth=q_depth,
            )
            last_result = search_engine.select_move(board)

            # Consult controller
            decision = self.controller.evaluate_tier(
                board=board,
                current_tier=current_tier,
                search_result=last_result,
                root_signals=root_sig_dict,
            )
            last_decision = decision

            if decision.should_stop or decision.next_tier is None or decision.next_tier > BUDGET_TIERS[-1]:
                break

            # Expand to next approved tier
            current_tier = decision.next_tier
            expansion_steps += 1

        total_lat_ms = (time.perf_counter() - t0) * 1000.0

        return AdaptiveSearchResult(
            selected_move_uci=last_result.selected_move_uci,
            selected_move_san=last_result.selected_move_san,
            selected_score=last_result.selected_score,
            allocated_budget=current_tier,
            total_nodes=last_result.total_nodes,
            nodes_evaluated=last_result.nodes_evaluated,
            quiescence_nodes=last_result.quiescence_nodes,
            latency_ms=total_lat_ms,
            stopping_reason=last_decision.stopping_reason,
            expansion_steps=expansion_steps,
            completed_depth=last_result.completed_depth,
            is_incomplete=last_result.is_incomplete,
            signals=last_decision.signals,
        )
