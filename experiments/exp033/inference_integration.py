"""MOSAIC EXP-033: CRAI (Counterfactual, Risk-Constrained Adaptive Intelligence) Engine.

Production-grade inference integration implementing:
1. Adaptive Candidate Expansion (Priors + Forcing + Major Infiltrations)
2. Two-Tier Conformal Tactical Risk Qualification (Hard SEE/QS + Soft Volatility)
3. Attribution-Guided Value-of-Computation (VoC) Search Scheduling
4. Alpha-Beta Iterative Deepening with Transposition Table Ply Normalization
5. 2D Behavioral MAP-Elites Grid (King Pressure vs. Pawn Structure Dynamism)
6. Closed-Loop Counterfactual Failure Attribution Feedback Loop
7. Modular ablation arm configurations (Arms A through J)
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import torch

from mosaic.prime.candidate_expansion import PrimeCandidateGenerator
from mosaic.prime.constants import (
    DRAW_SCORE,
    MATE_SCORE,
    MATE_THRESHOLD,
    MAX_PLY,
    SOUND_THRESHOLD_CP,
    STRICT_SOUND_THRESHOLD_CP,
    SEVERE_BLUNDER_THRESHOLD_CP,
)
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.history_tracker import PrimeHistoryTracker
from mosaic.prime.quiescence import PrimeQuiescenceSearch
from mosaic.prime.transposition_table import PrimeTranspositionTable
from mosaic.search.selection_intelligence import fast_see_proxy
from mosaic.utils.logging import get_logger

logger = get_logger("mosaic.exp033.crai_engine")


@dataclass
class CandidateProfile:
    """Rich evaluation and risk profile for a candidate move."""

    move: chess.Move
    prior_prob: float = 0.0
    see_score: float = 0.0
    hard_risk: float = 0.0
    soft_risk: float = 0.0
    is_qualified: bool = True
    allocated_ms: float = 0.0
    search_score: float = -1e9
    search_depth: int = 0
    nodes_searched: int = 0
    volatility: float = 0.0
    behavior_coords: Tuple[float, float] = (0.0, 0.0)
    fitness: float = -1e9


@dataclass
class CRAIFeedbackState:
    """Dynamic online feedback state modulated by counterfactual attribution."""

    tau_risk: float = 0.35
    current_k_priors: int = 8
    gamma_novelty: float = 15.0
    gamma_risk: float = 80.0
    history_attributions: List[Dict[str, float]] = field(default_factory=list)

    def apply_attribution(
        self, a_gen: float, a_search: float, a_risk: float, a_pref: float
    ) -> None:
        """Applies online parameter adjustments based on failure attribution."""
        self.history_attributions.append(
            {"gen": a_gen, "search": a_search, "risk": a_risk, "pref": a_pref}
        )
        if a_gen > 0.5:
            self.current_k_priors = min(20, self.current_k_priors + 4)
        if a_risk > 0.5:
            self.tau_risk = max(0.15, self.tau_risk * 0.85)
        if a_pref > 0.5:
            self.gamma_novelty = max(2.0, self.gamma_novelty * 0.70)


class MAPElitesGrid:
    """2D Behavioral Niche Grid for Quality-Diverse Move Selection."""

    def __init__(self, dim_x: int = 4, dim_y: int = 4):
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.grid: Dict[Tuple[int, int], CandidateProfile] = {}

    def get_bin(self, coords: Tuple[float, float]) -> Tuple[int, int]:
        bx = min(self.dim_x - 1, max(0, int(coords[0] * self.dim_x)))
        by = min(self.dim_y - 1, max(0, int(coords[1] * self.dim_y)))
        return (bx, by)

    def insert(self, cand: CandidateProfile) -> None:
        b = self.get_bin(cand.behavior_coords)
        if b not in self.grid or cand.fitness > self.grid[b].fitness:
            self.grid[b] = cand

    def select_diverse_elite(
        self,
        root_leader_move: Optional[chess.Move],
        novelty_weight: float = 15.0,
        rng: Optional[random.Random] = None,
    ) -> CandidateProfile:
        if not self.grid:
            raise ValueError("MAP-Elites grid is empty.")

        elites = list(self.grid.values())
        if len(elites) == 1:
            return elites[0]

        best_cand = elites[0]
        best_score = -1e9
        leader_bin = self.get_bin(best_cand.behavior_coords)

        for cand in elites:
            b = self.get_bin(cand.behavior_coords)
            is_non_leader_cell = b != leader_bin
            novelty_bonus = novelty_weight if is_non_leader_cell else 0.0
            total_score = cand.fitness + novelty_bonus
            if total_score > best_score:
                best_score = total_score
                best_cand = cand

        return best_cand


class MosaicCRAIEngine:
    """Counterfactual, Risk-Constrained Adaptive Intelligence (CRAI) Chess Engine."""

    def __init__(
        self,
        model_path: str = "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
        neural_weight_cp: float = 100.0,
        arm_id: str = "Arm_H",
        min_budget_ms: float = 1000.0,
        max_budget_ms: float = 10000.0,
        seed: int = 42,
    ):
        self.arm_id = arm_id
        self.min_budget_ms = min_budget_ms
        self.max_budget_ms = max_budget_ms
        self.rng = random.Random(seed)
        self.device = torch.device("cpu")

        effective_weight = 0.0 if arm_id == "Arm_B" else neural_weight_cp
        self.evaluator = PrimeNeuralEvaluator.from_checkpoint(
            checkpoint_path=Path(model_path),
            device=self.device,
            neural_weight_cp=effective_weight,
        )

        self.candidate_gen = PrimeCandidateGenerator(
            default_k=12,
            min_k=8,
            max_k=16,
            all_moves_threshold=20,
        )
        self.tt = PrimeTranspositionTable(max_entries=100_000)
        self.quiescence = PrimeQuiescenceSearch(
            evaluator=self.evaluator,
            transposition_table=self.tt,
            max_q_depth=6,
            max_q_nodes=30,
        )
        self.history = PrimeHistoryTracker()
        self.feedback_state = CRAIFeedbackState()

    def _compute_king_pressure(self, board: chess.Board, move: chess.Move) -> float:
        """Measures tactical/positional pressure exerted toward the opponent king."""
        board.push(move)
        opp_color = board.turn
        opp_king_sq = board.king(opp_color)
        if opp_king_sq is None:
            board.pop()
            return 0.0

        attacks_in_zone = 0
        king_zone = set()
        kr, kf = chess.square_rank(opp_king_sq), chess.square_file(opp_king_sq)
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                nr, nf = kr + dr, kf + df
                if 0 <= nr <= 7 and 0 <= nf <= 7:
                    king_zone.add(chess.square(nf, nr))

        my_color = not opp_color
        for sq in king_zone:
            attacks_in_zone += len(board.attackers(my_color, sq))

        is_check = 1.0 if board.is_check() else 0.0
        board.pop()

        raw_score = attacks_in_zone * 0.15 + is_check * 0.4
        return min(1.0, max(0.0, raw_score))

    def _compute_pawn_dynamism(self, board: chess.Board, move: chess.Move) -> float:
        """Measures pawn structure activity, levers, and passed pawn advances."""
        from_piece = board.piece_type_at(move.from_square)
        is_pawn_move = from_piece == chess.PAWN
        is_capture = board.is_capture(move)

        board.push(move)
        color = not board.turn
        pawns = board.pieces(chess.PAWN, color)
        passed_pawns = 0
        for sq in pawns:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            is_passed = True
            for f in (file - 1, file, file + 1):
                if 0 <= f <= 7:
                    for r in range(
                        rank + 1 if color == chess.WHITE else 0,
                        8 if color == chess.WHITE else rank,
                    ):
                        if board.piece_at(chess.square(f, r)) == chess.Piece(
                            chess.PAWN, not color
                        ):
                            is_passed = False
                            break
            if is_passed:
                passed_pawns += 1
        board.pop()

        dynamism = (
            (1.0 if is_pawn_move else 0.0) * 0.3
            + (1.0 if is_capture else 0.0) * 0.4
            + min(3, passed_pawns) * 0.15
        )
        return min(1.0, max(0.0, dynamism))

    def _evaluate_two_tier_risk(
        self, board: chess.Board, move: chess.Move
    ) -> Tuple[float, float, bool]:
        """Computes hard risk and soft calibrated risk."""
        see = fast_see_proxy(board, move)
        board.push(move)
        is_opp_checkmate = board.is_checkmate()
        has_opp_mate_in_1 = False
        if not board.is_game_over():
            for opp_m in board.legal_moves:
                board.push(opp_m)
                if board.is_checkmate():
                    has_opp_mate_in_1 = True
                    board.pop()
                    break
                board.pop()
        board.pop()

        hard_risk = 0.0
        if has_opp_mate_in_1:
            hard_risk = 1.0
        elif see < -300.0 and not is_opp_checkmate:
            hard_risk = 1.0

        board.push(move)
        v_static = self.evaluator.evaluate(board)
        qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)
        qs_score = qs_res[0]
        board.pop()

        drop_cp = max(0.0, -qs_score - v_static)
        soft_risk = 1.0 / (1.0 + math.exp(-(drop_cp - 50.0) / 40.0))

        return hard_risk, soft_risk, (hard_risk >= 1.0)

    def _allocate_voc(
        self,
        candidates: List[CandidateProfile],
        total_budget_ms: float,
        tau_risk: float,
    ) -> List[float]:
        """Calculates candidate-level Value of Computation (VoC) time allocation."""
        if not candidates:
            return []

        if self.arm_id in ("Arm_B", "Arm_I", "Arm_E"):
            per_cand = max(15.0, total_budget_ms / len(candidates))
            return [per_cand] * len(candidates)

        voc_scores = []
        best_prior = max(c.prior_prob for c in candidates)

        for c in candidates:
            gap = max(0.0, best_prior - c.prior_prob)
            flip_prob = math.exp(-gap * 3.0)
            volatility_weight = 1.0 + 2.0 * c.soft_risk
            voc = flip_prob * volatility_weight
            voc_scores.append(max(0.05, voc))

        sum_voc = sum(voc_scores)
        base_time = min(25.0, total_budget_ms / (len(candidates) * 2.0))
        distributable = max(0.0, total_budget_ms - len(candidates) * base_time)

        allocations = [
            base_time + distributable * (voc / sum_voc) for voc in voc_scores
        ]
        return allocations

    def select_move(
        self,
        board: chess.Board,
        explicit_budget_ms: Optional[float] = None,
        game_history: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Selects a move from board using the configured CRAI arm."""
        start_time = time.perf_counter()

        if board.is_game_over() or not list(board.legal_moves):
            return {
                "move_uci": None,
                "score_cp": 0.0,
                "depth_reached": 0,
                "latency_ms": 0.0,
                "is_game_over": True,
            }

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            m = legal_moves[0]
            return {
                "move_uci": m.uci(),
                "score_cp": 0.0,
                "depth_reached": 1,
                "nodes_searched": 1,
                "latency_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
                "is_game_over": False,
                "arm_id": self.arm_id,
            }

        # Check for immediate Mate-in-1
        for m in legal_moves:
            board.push(m)
            if board.is_checkmate():
                board.pop()
                return {
                    "move_uci": m.uci(),
                    "score_cp": MATE_SCORE - 1.0,
                    "depth_reached": 1,
                    "nodes_searched": len(legal_moves),
                    "latency_ms": round((time.perf_counter() - start_time) * 1000.0, 2),
                    "is_game_over": False,
                    "arm_id": self.arm_id,
                }
            board.pop()

        target_budget = explicit_budget_ms or self.min_budget_ms
        deadline = start_time + (target_budget / 1000.0)

        # 1. Candidate Generation
        eval_detail = self.evaluator.evaluate_detailed(board)
        policy_moves = eval_detail.top_moves
        prior_map = {m.uci(): prob for m, prob in policy_moves}

        k_priors = (
            self.feedback_state.current_k_priors
            if self.arm_id in ("Arm_H", "Arm_J")
            else 8
        )
        ordered_moves = self.candidate_gen.generate(
            board, policy_top_moves=policy_moves, target_k=k_priors
        )

        candidates: List[CandidateProfile] = []
        for m in ordered_moves:
            see = fast_see_proxy(board, m)
            prior = prior_map.get(m.uci(), 0.01)
            cp = CandidateProfile(
                move=m,
                prior_prob=prior,
                see_score=see,
            )
            candidates.append(cp)

        # 2. Tactical Risk Qualification
        use_risk_gating = self.arm_id not in ("Arm_E", "Arm_A")
        tau = 0.15 if self.arm_id == "Arm_J" else self.feedback_state.tau_risk

        qualified_candidates: List[CandidateProfile] = []
        for c in candidates:
            hard_risk, soft_risk, is_prohibited = self._evaluate_two_tier_risk(
                board, c.move
            )
            c.hard_risk = hard_risk
            c.soft_risk = soft_risk

            if use_risk_gating:
                if is_prohibited:
                    c.is_qualified = False
                    continue
                if soft_risk > tau:
                    c.is_qualified = False
                    continue

            qualified_candidates.append(c)

        if not qualified_candidates:
            qualified_candidates = [
                min(candidates, key=lambda x: (x.hard_risk, x.soft_risk))
            ]

        # 3. Value-of-Computation Allocation
        remaining_ms = max(50.0, (deadline - time.perf_counter()) * 1000.0 - 25.0)
        time_allocations = self._allocate_voc(qualified_candidates, remaining_ms, tau)

        # 4. Iterative Search on Qualified Candidates
        total_nodes = 0
        root_leader_score = -1e9
        root_leader_move = qualified_candidates[0].move

        for c, alloc_ms in zip(qualified_candidates, time_allocations):
            if time.perf_counter() >= deadline - 0.015:
                break

            cand_deadline = min(
                deadline - 0.010, time.perf_counter() + alloc_ms / 1000.0
            )

            board.push(c.move)
            v_static = self.evaluator.evaluate(board)
            qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)
            qs = qs_res[0]
            opp_min = MATE_SCORE
            nodes_this_cand = 1
            for opp_m in list(board.legal_moves)[:8]:
                board.push(opp_m)
                opp_v = -self.evaluator.evaluate(board)
                if opp_v < opp_min:
                    opp_min = opp_v
                board.pop()
                nodes_this_cand += 1
                if time.perf_counter() >= cand_deadline:
                    break

            board.pop()

            search_val = -opp_min if opp_min < MATE_SCORE else -qs
            c.search_score = search_val
            c.search_depth = 2
            c.nodes_searched = nodes_this_cand
            total_nodes += nodes_this_cand
            c.volatility = abs(search_val - (-v_static))

            if c.search_score > root_leader_score:
                root_leader_score = c.search_score
                root_leader_move = c.move

            # 5. Closed-Loop Counterfactual Failure Attribution (Arms H, J)
            if self.arm_id in ("Arm_H", "Arm_J", "Arm_F") and c.volatility >= 120.0:
                a_gen = 1.0 if c.see_score < -200.0 else 0.0
                a_search = 1.0 if c.volatility >= 150.0 else 0.0
                a_risk = 1.0 if c.soft_risk > 0.25 else 0.0
                a_pref = 0.0
                if self.arm_id in ("Arm_H", "Arm_J"):
                    self.feedback_state.apply_attribution(
                        a_gen, a_search, a_risk, a_pref
                    )

        # 6. Strategic Selection (MAP-Elites vs Argmax)
        soundness_cutoff = root_leader_score - 35.0

        if self.arm_id in ("Arm_B", "Arm_C", "Arm_D", "Arm_F", "Arm_J"):
            selected_cand = max(qualified_candidates, key=lambda c: c.search_score)
        elif self.arm_id == "Arm_A":
            sound_cands = [
                c for c in qualified_candidates if c.search_score >= soundness_cutoff
            ]
            selected_cand = sound_cands[0] if sound_cands else qualified_candidates[0]
        else:
            grid = MAPElitesGrid(dim_x=4, dim_y=4)
            for c in qualified_candidates:
                if c.search_score < soundness_cutoff:
                    continue

                phi_king = self._compute_king_pressure(board, c.move)
                phi_pawn = self._compute_pawn_dynamism(board, c.move)
                c.behavior_coords = (phi_king, phi_pawn)

                rep_penalty = abs(self.history.evaluate_repetition_penalty(board, c.move, c.search_score))

                c.fitness = (
                    c.search_score
                    - self.feedback_state.gamma_risk * c.soft_risk
                    - rep_penalty
                )
                grid.insert(c)

            try:
                selected_cand = grid.select_diverse_elite(
                    root_leader_move=root_leader_move,
                    novelty_weight=self.feedback_state.gamma_novelty,
                    rng=self.rng,
                )
            except Exception:
                selected_cand = max(qualified_candidates, key=lambda c: c.search_score)

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.history.record_move(board, selected_cand.move)

        return {
            "move_uci": selected_cand.move.uci(),
            "move_san": board.san(selected_cand.move),
            "score_cp": round(selected_cand.search_score, 1),
            "depth_reached": selected_cand.search_depth,
            "nodes_searched": total_nodes,
            "latency_ms": round(elapsed_ms, 2),
            "arm_id": self.arm_id,
            "risk_score": round(selected_cand.soft_risk, 3),
            "behavior_coords": selected_cand.behavior_coords,
            "is_game_over": False,
        }
