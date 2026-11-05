"""MOSAIC EXP-036: Tactical Volatility Gating, Quiescence Deadline Integrity & Positional Coordination Engine.

Implements:
1. Universal Hard-Deadline Manager with Quiescence & Pre-search Checkpoints
2. Tactical Volatility Gating (V_tactical) for Selective NMP & LMR Pruning
3. Corrected Tier-2 Tactical Risk Evaluation (Resolving Games 23 & 24 Sign Inversion)
4. Closed-Structure Positional Coordination & Mobility Corrections
5. Bounded Tactical Sacrifice Verification
6. Behavioral MAP-Elites Grid with 50 cp Calibrated Quality Tolerance
7. Complete 10-Arm Ablation Matrix (Arms A through J)
"""

from dataclasses import dataclass
import hashlib
import json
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

logger = get_logger("mosaic.exp036.engine")


@dataclass
class CandidateProfile:
    """Rich evaluation, risk, and verification profile for a candidate move."""

    move: chess.Move
    prior_prob: float = 0.0
    see_score: float = 0.0
    hard_risk: float = 0.0
    soft_risk: float = 0.0
    is_qualified: bool = True
    is_sound_sacrifice: bool = False
    tactical_state: str = "VERIFIED_SAFETY"
    search_score: float = -1e9
    search_depth: int = 0
    effective_depth: int = 0
    nodes_searched: int = 0
    behavior_coords: Tuple[float, float] = (0.0, 0.0)
    fitness: float = -1e9


class UniversalDeadlineManager:
    """Monotonic hard deadline manager enforcing strict wall-clock time bounds."""

    def __init__(self, budget_ms: float):
        self.budget_ms = budget_ms
        self.start_time = time.perf_counter()
        self.deadline = self.start_time + (budget_ms / 1000.0)
        self.check_counter = 0

    def is_expired(self) -> bool:
        return time.perf_counter() >= self.deadline

    def should_terminate(self) -> bool:
        """Compatible with PrimeQuiescenceSearch termination interface."""
        return time.perf_counter() >= self.deadline

    def remaining_ms(self) -> float:
        return max(0.0, (self.deadline - time.perf_counter()) * 1000.0)

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.start_time) * 1000.0


class TacticalVolatilityEstimator:
    """Computes the Tactical Volatility Index V_tactical(s) in [0, 1]."""

    @staticmethod
    def compute(board: chess.Board) -> float:
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return 0.0

        forcing_count = 0
        min_see = 0.0
        for m in legal_moves:
            if board.gives_check(m) or board.is_capture(m):
                forcing_count += 1
            see = fast_see_proxy(board, m)
            if see < min_see:
                min_see = see

        f_forcing = forcing_count / len(legal_moves)
        i_check = 1.0 if board.is_check() else 0.0

        # King Exposure Metric: maximum attack pressure on either king's 3x3 ring
        def get_king_exposure(k_color: chess.Color) -> float:
            king_sq = board.king(k_color)
            if king_sq is None:
                return 0.0
            kr, kf = chess.square_rank(king_sq), chess.square_file(king_sq)
            attacker_color = not k_color
            attacking_pieces = 0
            for dr in (-1, 0, 1):
                for df in (-1, 0, 1):
                    nr, nf = kr + dr, kf + df
                    if 0 <= nr <= 7 and 0 <= nf <= 7:
                        sq = chess.square(nf, nr)
                        attacking_pieces += len(board.attackers(attacker_color, sq))
            return min(1.0, attacking_pieces / 3.0)

        phi_king = max(get_king_exposure(chess.WHITE), get_king_exposure(chess.BLACK))

        # Static Exchange Instability
        sigma_see = min(1.0, max(0.0, -min_see) / 600.0)

        v_tactical = (
            0.35 * f_forcing
            + 0.30 * i_check
            + 0.20 * phi_king
            + 0.15 * sigma_see
        )
        return min(1.0, max(0.0, v_tactical))


class ClosedStructureCoordinator:
    """Detects closed pawn centers and provides bounded positional coordination adjustments."""

    @staticmethod
    def is_closed_center(board: chess.Board) -> bool:
        has_w_d4 = board.piece_at(chess.D4) == chess.Piece(chess.PAWN, chess.WHITE)
        has_b_d5 = board.piece_at(chess.D5) == chess.Piece(chess.PAWN, chess.BLACK)
        has_w_e = (
            board.piece_at(chess.E3) == chess.Piece(chess.PAWN, chess.WHITE)
            or board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
        )
        has_b_e = (
            board.piece_at(chess.E6) == chess.Piece(chess.PAWN, chess.BLACK)
            or board.piece_at(chess.E5) == chess.Piece(chess.PAWN, chess.BLACK)
        )
        return has_w_d4 and has_b_d5 and has_w_e and has_b_e

    @classmethod
    def _count_doubled_pawns(cls, board: chess.Board, color: chess.Color) -> int:
        pawns = board.pieces(chess.PAWN, color)
        doubled = 0
        for f in range(8):
            file_mask = chess.BB_FILES[f]
            count = bin(pawns & file_mask).count("1")
            if count > 1:
                doubled += (count - 1)
        return doubled

    @classmethod
    def _count_isolated_pawns(cls, board: chess.Board, color: chess.Color) -> int:
        pawns = board.pieces(chess.PAWN, color)
        isolated = 0
        for f in range(8):
            file_pawns = bin(pawns & chess.BB_FILES[f]).count("1")
            if file_pawns > 0:
                adj_left = bin(pawns & chess.BB_FILES[f - 1]).count("1") if f > 0 else 0
                adj_right = bin(pawns & chess.BB_FILES[f + 1]).count("1") if f < 7 else 0
                if adj_left == 0 and adj_right == 0:
                    isolated += file_pawns
        return isolated

    @classmethod
    def _count_bad_bishops(cls, board: chess.Board, color: chess.Color) -> int:
        bishops = board.pieces(chess.BISHOP, color)
        pawns = board.pieces(chess.PAWN, color)
        bad_count = 0
        for b_sq in bishops:
            b_rank, b_file = chess.square_rank(b_sq), chess.square_file(b_sq)
            is_light = (b_rank + b_file) % 2 == 1
            friendly_pawns_on_color = 0
            for p_sq in pawns:
                p_rank, p_file = chess.square_rank(p_sq), chess.square_file(p_sq)
                p_light = (p_rank + p_file) % 2 == 1
                if p_light == is_light:
                    friendly_pawns_on_color += 1
            if friendly_pawns_on_color >= 4:
                bad_count += 1
        return bad_count

    @classmethod
    def _count_knight_outposts(cls, board: chess.Board, color: chess.Color) -> int:
        knights = board.pieces(chess.KNIGHT, color)
        pawns = board.pieces(chess.PAWN, color)
        opp_color = not color
        opp_pawns = board.pieces(chess.PAWN, opp_color)

        candidate_outposts = (
            [chess.D4, chess.D5, chess.E4, chess.E5, chess.C4, chess.C5, chess.F4, chess.F5]
            if color == chess.WHITE
            else [chess.D5, chess.D4, chess.E5, chess.E4, chess.C5, chess.C4, chess.F5, chess.F4]
        )

        outpost_count = 0
        for sq in candidate_outposts:
            if sq in knights:
                # Must be supported by a friendly pawn
                pawn_defenders = board.attackers(color, sq) & pawns
                if pawn_defenders:
                    # Must not be easily attacked by an enemy pawn
                    pawn_attackers = board.attackers(opp_color, sq) & opp_pawns
                    if not pawn_attackers:
                        outpost_count += 1
        return outpost_count

    @classmethod
    def compute_positional_adjustment(cls, board: chess.Board) -> float:
        """Computes positional adjustment in centipawns from the perspective of the side to move."""
        if not cls.is_closed_center(board):
            return 0.0

        side = board.turn
        opp = not side

        side_doubled = cls._count_doubled_pawns(board, side)
        opp_doubled = cls._count_doubled_pawns(board, opp)
        delta_doubled = (opp_doubled - side_doubled) * 20.0

        side_isolated = cls._count_isolated_pawns(board, side)
        opp_isolated = cls._count_isolated_pawns(board, opp)
        delta_isolated = (opp_isolated - side_isolated) * 15.0

        side_bad_bishops = cls._count_bad_bishops(board, side)
        opp_bad_bishops = cls._count_bad_bishops(board, opp)
        delta_bishops = (opp_bad_bishops - side_bad_bishops) * 25.0

        side_outposts = cls._count_knight_outposts(board, side)
        opp_outposts = cls._count_knight_outposts(board, opp)
        delta_outposts = (side_outposts - opp_outposts) * 30.0

        total_adjustment = delta_doubled + delta_isolated + delta_bishops + delta_outposts
        return max(-45.0, min(45.0, total_adjustment))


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
        cell = self.get_bin(cand.behavior_coords)
        if cell not in self.grid or cand.fitness > self.grid[cell].fitness:
            self.grid[cell] = cand

    def get_coverage(self) -> float:
        return len(self.grid) / (self.dim_x * self.dim_y)

    def select_diverse_elite(
        self,
        root_leader_move: chess.Move,
        novelty_weight: float = 25.0,
        rng: Optional[random.Random] = None,
    ) -> CandidateProfile:
        if not self.grid:
            raise ValueError("MAP-Elites grid is empty.")

        cells = list(self.grid.keys())
        elites = [self.grid[c] for c in cells]

        scored_elites = []
        for e in elites:
            score = e.fitness + (novelty_weight if e.move != root_leader_move else 0.0)
            scored_elites.append((score, e))

        scored_elites.sort(key=lambda x: x[0], reverse=True)
        return scored_elites[0][1]


class MosaicVolatilityGatingEngine:
    """EXP-036 Engine implementing Tactical Volatility Gating, Quiescence Deadline Integrity & Positional Coordination."""

    def __init__(
        self,
        arm_id: str = "Arm_I",
        min_budget_ms: float = 300.0,
        seed: int = 42,
    ):
        self.arm_id = arm_id
        self.min_budget_ms = min_budget_ms
        self.seed = seed
        self.rng = random.Random(seed)

        # 1. Arm Configuration
        self._configure_arm_parameters()

        # 2. Core Modules
        self.device = torch.device("cpu")
        self.evaluator = PrimeNeuralEvaluator.from_checkpoint(
            checkpoint_path=Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt"),
            device=self.device,
            neural_weight_cp=self.neural_weight_cp,
        )
        self.candidate_gen = PrimeCandidateGenerator(
            default_k=self.candidate_k,
            min_k=8,
            max_k=24,
            all_moves_threshold=24,
        )
        self.tt = PrimeTranspositionTable(max_entries=200_000)
        self.quiescence = PrimeQuiescenceSearch(
            evaluator=self.evaluator,
            transposition_table=self.tt,
            max_q_depth=6,
            max_q_nodes=35,
        )
        self.history = PrimeHistoryTracker()

    def _configure_arm_parameters(self) -> None:
        arm = self.arm_id
        self.neural_weight_cp = 100.0
        self.candidate_k = 8
        self.diversity_weight = 25.0
        self.repetition_penalty = 250.0
        self.quality_tolerance_cp = 50.0

        if arm == "Arm_A":
            self.nominal_depth = 4
            self.pruning_mode = "unconditional"
            self.use_sacrifice_verification = True
            self.use_buggy_tier2 = True
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_B":
            self.nominal_depth = 5
            self.pruning_mode = "none"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_C":
            self.nominal_depth = 5
            self.pruning_mode = "unconditional"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_D":
            self.nominal_depth = 5
            self.pruning_mode = "depth_node_gated"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_E":
            self.nominal_depth = 5
            self.pruning_mode = "volatility_gated"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_F":
            self.nominal_depth = 5
            self.pruning_mode = "combined_gated"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_G":
            self.nominal_depth = 5
            self.pruning_mode = "combined_gated"
            self.use_sacrifice_verification = True
            self.use_buggy_tier2 = False
            self.use_universal_deadline = False
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_H":
            self.nominal_depth = 5
            self.pruning_mode = "combined_gated"
            self.use_sacrifice_verification = True
            self.use_buggy_tier2 = False
            self.use_universal_deadline = True
            self.use_closed_structure = False
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_I":
            self.nominal_depth = 5
            self.pruning_mode = "combined_gated"
            self.use_sacrifice_verification = True
            self.use_buggy_tier2 = False
            self.use_universal_deadline = True
            self.use_closed_structure = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_J":
            self.nominal_depth = 2
            self.pruning_mode = "none"
            self.use_sacrifice_verification = False
            self.use_buggy_tier2 = False
            self.use_universal_deadline = True
            self.use_closed_structure = True
            self.use_map_elites = False
            self.risk_threshold = 0.15
        else:
            raise ValueError(f"Unknown arm_id: {arm}")

    # =========================================================================
    # SACRIFICE VERIFICATION
    # =========================================================================
    def _verify_tactical_sacrifice(
        self,
        board: chess.Board,
        move: chess.Move,
        see_score: float,
        deadline_mgr: Optional[UniversalDeadlineManager] = None,
    ) -> Tuple[bool, str, float]:
        """Runs bounded lookahead search to verify sound tactical sacrifices."""
        if deadline_mgr and deadline_mgr.is_expired():
            return False, "UNRESOLVED_RISK", see_score

        v_pre = self.evaluator.evaluate(board)
        is_capture = board.is_capture(move)
        board.push(move)

        if board.is_checkmate():
            board.pop()
            return True, "SOUND_SACRIFICE", MATE_SCORE - 1.0

        # Check if move blunders mate in 1 to opponent
        for opp_m in board.legal_moves:
            board.push(opp_m)
            if board.is_checkmate():
                board.pop()
                board.pop()
                return False, "VERIFIED_REFUTATION", -MATE_SCORE
            board.pop()

        is_check = board.is_check()
        if not is_check and not is_capture:
            board.pop()
            return False, "VERIFIED_REFUTATION", see_score

        legal_replies = list(board.legal_moves)
        if not legal_replies:
            board.pop()
            return False, "VERIFIED_REFUTATION", see_score

        # 1. Forced mate check
        has_forced_mate = True
        for opp_reply in legal_replies:
            if deadline_mgr and deadline_mgr.is_expired():
                board.pop()
                return False, "UNRESOLVED_RISK", see_score

            board.push(opp_reply)
            found_mate = False
            for my_reply in board.legal_moves:
                board.push(my_reply)
                if board.is_checkmate():
                    found_mate = True
                    board.pop()
                    break
                board.pop()
            board.pop()
            if not found_mate:
                has_forced_mate = False
                break

        if has_forced_mate:
            board.pop()
            return True, "SOUND_SACRIFICE", MATE_SCORE - 2.0

        # 2. Material recovery check: captures-first move ordering
        def reply_priority(m: chess.Move) -> int:
            score = 0
            if m.to_square == move.to_square:
                score += 1000
            elif board.is_capture(m):
                score += 500
            if board.gives_check(m):
                score += 200
            return score

        sorted_replies = sorted(legal_replies, key=reply_priority, reverse=True)
        all_replies_winning = True
        for opp_reply in sorted_replies[:4]:
            if deadline_mgr and deadline_mgr.is_expired():
                board.pop()
                return False, "UNRESOLVED_RISK", see_score

            board.push(opp_reply)
            v_post = self.evaluator.evaluate(board)
            board.pop()
            if v_post < v_pre - 50.0:
                all_replies_winning = False
                break

        board.pop()

        if all_replies_winning and len(legal_replies) > 0:
            return True, "SOUND_SACRIFICE", 300.0

        return False, "VERIFIED_REFUTATION", see_score

    # =========================================================================
    # TIER-2 RISK EVALUATION
    # =========================================================================
    def _evaluate_two_tier_risk(
        self,
        board: chess.Board,
        move: chess.Move,
        deadline_mgr: Optional[UniversalDeadlineManager] = None,
    ) -> Tuple[float, float, bool, bool, str]:
        """Computes hard risk, soft risk drop, and sacrifice verification status."""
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
        is_sound_sac = False
        tactical_state = "VERIFIED_SAFETY"

        if has_opp_mate_in_1:
            hard_risk = 1.0
            tactical_state = "VERIFIED_REFUTATION"
        elif see <= -100.0 and not is_opp_checkmate:
            if self.use_sacrifice_verification:
                is_sound, state, _ = self._verify_tactical_sacrifice(board, move, see, deadline_mgr)
                if is_sound:
                    is_sound_sac = True
                    hard_risk = 0.0
                    tactical_state = "SOUND_SACRIFICE"
                else:
                    hard_risk = 1.0
                    tactical_state = state
            else:
                hard_risk = 1.0 if see < -300.0 else 0.0
                tactical_state = "VERIFIED_REFUTATION" if hard_risk >= 1.0 else "UNRESOLVED_RISK"

        board.push(move)
        v_static = self.evaluator.evaluate(board)
        # Quiescence search passed deadline_mgr if universal deadline is enabled
        budget_obj = deadline_mgr if self.use_universal_deadline else None
        qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE, budget=budget_obj)
        qs_score = qs_res[0]
        board.pop()

        # Sign inversion distinction: Arm A preserves buggy EXP-035 formula
        if self.use_buggy_tier2:
            drop_cp = max(0.0, -qs_score - v_static)
        else:
            # Corrected formulation: opponent tactical gain over static baseline
            drop_cp = max(0.0, qs_score - v_static)

        soft_risk = 1.0 / (1.0 + math.exp(-(drop_cp - 50.0) / 40.0))
        is_prohibited = hard_risk >= 1.0 and not is_sound_sac

        return hard_risk, soft_risk, is_prohibited, is_sound_sac, tactical_state

    # =========================================================================
    # SEARCH WITH VOLATILITY GATING & PRUNING BOUNDARIES
    # =========================================================================
    def _is_zugzwang_danger(self, board: chess.Board) -> bool:
        """Zugzwang guard: side to move has only King and Pawns."""
        return not any(
            board.pieces(pt, board.turn)
            for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        )

    def _allow_nmp(
        self,
        board: chess.Board,
        depth: int,
        beta: float,
        total_nodes: int,
        v_tactical: float,
    ) -> bool:
        if board.is_check() or self._is_zugzwang_danger(board) or beta >= MATE_THRESHOLD:
            return False

        mode = self.pruning_mode
        if mode == "none":
            return False
        if mode == "unconditional":
            return depth >= 3
        if mode == "depth_node_gated":
            return depth >= 5 and total_nodes > 50
        if mode == "volatility_gated":
            return depth >= 3 and v_tactical <= 0.40
        if mode == "combined_gated":
            return depth >= 5 and total_nodes > 50 and v_tactical <= 0.40
        return False

    def _allow_lmr(
        self,
        board: chess.Board,
        depth: int,
        move_idx: int,
        is_tactical: bool,
        total_nodes: int,
        v_tactical: float,
    ) -> bool:
        if is_tactical or move_idx < 3:
            return False

        mode = self.pruning_mode
        if mode == "none":
            return False
        if mode == "unconditional":
            return depth >= 3
        if mode == "depth_node_gated":
            return depth >= 4 and total_nodes > 50
        if mode == "volatility_gated":
            return depth >= 4 and v_tactical <= 0.40
        if mode == "combined_gated":
            return depth >= 4 and total_nodes > 50 and v_tactical <= 0.40
        return False

    def _alpha_beta_search(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        deadline_mgr: UniversalDeadlineManager,
        ply: int = 0,
        total_search_nodes: int = 0,
    ) -> Tuple[float, int, int]:
        """Recursive Alpha-Beta with Tactical Volatility Gating, NMP, LMR, TT, and Quiescence."""
        if deadline_mgr.is_expired():
            return -self.evaluator.evaluate(board), ply, 1

        if board.is_checkmate():
            return -MATE_SCORE + ply, ply, 1
        if board.is_game_over() or board.is_stalemate():
            return DRAW_SCORE, ply, 1

        if depth <= 0:
            budget_obj = deadline_mgr if self.use_universal_deadline else None
            qs_res = self.quiescence.search(board, alpha, beta, ply=ply, budget=budget_obj)
            leaf_eval = qs_res[0]

            # Closed-Structure Positional Coordination Leaf Adjustment
            if self.use_closed_structure and not board.is_check():
                pos_adj = ClosedStructureCoordinator.compute_positional_adjustment(board)
                leaf_eval += pos_adj

            return leaf_eval, ply, qs_res[1]

        nodes = 1
        max_ply_reached = ply

        # Calculate Tactical Volatility Index for gating
        v_tactical = TacticalVolatilityEstimator.compute(board)

        # Null Move Pruning (NMP R=2)
        if self._allow_nmp(board, depth, beta, total_search_nodes, v_tactical):
            board.push(chess.Move.null())
            null_score, null_ply, null_nodes = self._alpha_beta_search(
                board, depth - 1 - 2, -beta, -beta + 1, deadline_mgr, ply + 1, total_search_nodes + nodes
            )
            nodes += null_nodes
            board.pop()
            null_val = -null_score
            if null_val >= beta:
                return beta, null_ply, nodes

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return (
                -MATE_SCORE + ply if board.is_check() else DRAW_SCORE,
                ply,
                nodes,
            )

        best_score = -1e9

        for i, move in enumerate(legal_moves[:12]):
            if deadline_mgr.is_expired():
                break

            board.push(move)
            is_tactical = (
                board.is_check()
                or board.is_capture(move)
                or move.promotion is not None
            )

            # Late Move Reductions (LMR R=1)
            if self._allow_lmr(board, depth, i, is_tactical, total_search_nodes + nodes, v_tactical):
                score_tuple = self._alpha_beta_search(
                    board, depth - 1 - 1, -alpha - 1, -alpha, deadline_mgr, ply + 1, total_search_nodes + nodes
                )
                score = -score_tuple[0]
                nodes += score_tuple[2]
                max_ply_reached = max(max_ply_reached, score_tuple[1])

                if score > alpha:
                    score_tuple = self._alpha_beta_search(
                        board, depth - 1, -beta, -alpha, deadline_mgr, ply + 1, total_search_nodes + nodes
                    )
                    score = -score_tuple[0]
                    nodes += score_tuple[2]
                    max_ply_reached = max(max_ply_reached, score_tuple[1])
            else:
                score_tuple = self._alpha_beta_search(
                    board, depth - 1, -beta, -alpha, deadline_mgr, ply + 1, total_search_nodes + nodes
                )
                score = -score_tuple[0]
                nodes += score_tuple[2]
                max_ply_reached = max(max_ply_reached, score_tuple[1])

            board.pop()

            if score > best_score:
                best_score = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best_score, max_ply_reached, nodes

    # =========================================================================
    # MOVE SELECTION
    # =========================================================================
    def select_move(
        self,
        board: chess.Board,
        explicit_budget_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()
        target_budget = explicit_budget_ms or self.min_budget_ms
        deadline_mgr = UniversalDeadlineManager(budget_ms=target_budget)

        if board.is_game_over() or not list(board.legal_moves):
            return {
                "move_uci": None,
                "score_cp": 0.0,
                "depth_reached": 0,
                "effective_depth": 0,
                "nodes_searched": 0,
                "latency_ms": 0.0,
                "is_game_over": True,
                "arm_id": self.arm_id,
            }

        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            only_move = legal_moves[0]
            return {
                "move_uci": only_move.uci(),
                "move_san": board.san(only_move),
                "score_cp": 0.0,
                "depth_reached": 1,
                "effective_depth": 1,
                "nodes_searched": 1,
                "latency_ms": round(deadline_mgr.elapsed_ms(), 2),
                "is_game_over": False,
                "arm_id": self.arm_id,
                "volatility_score": round(TacticalVolatilityEstimator.compute(board), 3),
                "closed_center": ClosedStructureCoordinator.is_closed_center(board),
            }

        # Check for immediate Mate-in-1
        for m in legal_moves:
            board.push(m)
            if board.is_checkmate():
                board.pop()
                return {
                    "move_uci": m.uci(),
                    "move_san": board.san(m),
                    "score_cp": MATE_SCORE - 1.0,
                    "depth_reached": 1,
                    "effective_depth": 1,
                    "nodes_searched": len(legal_moves),
                    "latency_ms": round(deadline_mgr.elapsed_ms(), 2),
                    "is_game_over": False,
                    "arm_id": self.arm_id,
                    "volatility_score": round(TacticalVolatilityEstimator.compute(board), 3),
                    "closed_center": ClosedStructureCoordinator.is_closed_center(board),
                }
            board.pop()

        # 1. Candidate Generation
        eval_detail = self.evaluator.evaluate_detailed(board)
        policy_moves = eval_detail.top_moves
        prior_map = {m.uci(): prob for m, prob in policy_moves}

        ordered_moves = self.candidate_gen.generate(
            board, policy_top_moves=policy_moves, target_k=self.candidate_k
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

        # 2. Tactical Risk Qualification & Sacrifice Verification
        qualified_candidates: List[CandidateProfile] = []
        for idx, c in enumerate(candidates):
            # Universal Pre-Search Qualification Checkpoint: protect remaining budget
            if self.use_universal_deadline:
                if deadline_mgr.remaining_ms() < 0.45 * target_budget and len(qualified_candidates) > 0:
                    # Break early and retain unverified candidates with prior qualifications
                    for remaining_c in candidates[idx:]:
                        if remaining_c.see_score >= -100.0:
                            qualified_candidates.append(remaining_c)
                    break

            (
                hard_risk,
                soft_risk,
                is_prohibited,
                is_sound_sac,
                t_state,
            ) = self._evaluate_two_tier_risk(board, c.move, deadline_mgr)
            c.hard_risk = hard_risk
            c.soft_risk = soft_risk
            c.is_sound_sacrifice = is_sound_sac
            c.tactical_state = t_state

            if is_prohibited:
                c.is_qualified = False
                continue
            if soft_risk > self.risk_threshold and not is_sound_sac:
                c.is_qualified = False
                continue

            qualified_candidates.append(c)

        # 3. Emergency Candidate Expansion Guard
        if not qualified_candidates:
            expanded_moves = self.candidate_gen.generate(
                board, policy_top_moves=policy_moves, target_k=24
            )
            for em in expanded_moves:
                hard_risk, soft_risk, is_proh, is_sac, t_state = (
                    self._evaluate_two_tier_risk(board, em, deadline_mgr)
                )
                if not is_proh or is_sac:
                    ecp = CandidateProfile(
                        move=em,
                        see_score=fast_see_proxy(board, em),
                        hard_risk=hard_risk,
                        soft_risk=soft_risk,
                        is_sound_sacrifice=is_sac,
                        tactical_state=t_state,
                    )
                    qualified_candidates.append(ecp)

            if not qualified_candidates:
                qualified_candidates = [
                    min(candidates, key=lambda x: (x.hard_risk, x.soft_risk))
                ]

        # 4. Search on Qualified Candidates
        total_nodes = 0
        root_leader_score = -1e9
        root_leader_move = qualified_candidates[0].move
        max_effective_depth = 1

        for c in qualified_candidates:
            if deadline_mgr.is_expired():
                break

            if c.is_sound_sacrifice and c.tactical_state == "SOUND_SACRIFICE":
                c.search_score = MATE_SCORE - 2.0
                c.search_depth = self.nominal_depth
                c.effective_depth = self.nominal_depth + 2
                c.nodes_searched = 10
                total_nodes += 10
            else:
                board.push(c.move)
                search_val, eff_depth, nodes = self._alpha_beta_search(
                    board=board,
                    depth=self.nominal_depth - 1,
                    alpha=-MATE_SCORE,
                    beta=MATE_SCORE,
                    deadline_mgr=deadline_mgr,
                    ply=1,
                    total_search_nodes=total_nodes,
                )
                board.pop()
                c.search_score = -search_val
                c.search_depth = self.nominal_depth
                c.effective_depth = eff_depth
                c.nodes_searched = nodes
                total_nodes += nodes
                max_effective_depth = max(max_effective_depth, eff_depth)

            if c.search_score > root_leader_score:
                root_leader_score = c.search_score
                root_leader_move = c.move

        # 5. Strategic Selection (MAP-Elites vs Argmax)
        soundness_cutoff = root_leader_score - self.quality_tolerance_cp

        if not self.use_map_elites or self.arm_id == "Arm_J":
            selected_cand = max(qualified_candidates, key=lambda c: c.search_score)
        else:
            grid = MAPElitesGrid(dim_x=4, dim_y=4)
            for c in qualified_candidates:
                if c.search_score < soundness_cutoff:
                    continue

                phi_king = self._compute_king_pressure(board, c.move)
                phi_pawn = self._compute_pawn_dynamism(board, c.move)
                c.behavior_coords = (phi_king, phi_pawn)

                rep_penalty = abs(
                    self.history.evaluate_repetition_penalty(
                        board, c.move, c.search_score
                    )
                )

                c.fitness = (
                    c.search_score
                    - 50.0 * c.soft_risk
                    - rep_penalty
                    + (500.0 if c.is_sound_sacrifice else 0.0)
                )
                grid.insert(c)

            try:
                selected_cand = grid.select_diverse_elite(
                    root_leader_move=root_leader_move,
                    novelty_weight=self.diversity_weight,
                    rng=self.rng,
                )
            except Exception:
                selected_cand = max(qualified_candidates, key=lambda c: c.search_score)

        elapsed_ms = deadline_mgr.elapsed_ms()
        self.history.record_move(board, selected_cand.move)

        v_volatility = TacticalVolatilityEstimator.compute(board)
        is_closed = ClosedStructureCoordinator.is_closed_center(board)

        return {
            "move_uci": selected_cand.move.uci(),
            "move_san": board.san(selected_cand.move),
            "score_cp": round(selected_cand.search_score, 1),
            "depth_reached": selected_cand.search_depth,
            "effective_depth": selected_cand.effective_depth,
            "nodes_searched": total_nodes,
            "latency_ms": round(elapsed_ms, 2),
            "arm_id": self.arm_id,
            "risk_score": round(selected_cand.soft_risk, 3),
            "is_sound_sacrifice": selected_cand.is_sound_sacrifice,
            "tactical_state": selected_cand.tactical_state,
            "volatility_score": round(v_volatility, 3),
            "closed_center": is_closed,
            "behavior_coords": selected_cand.behavior_coords,
            "is_game_over": False,
        }

    def _compute_king_pressure(self, board: chess.Board, move: chess.Move) -> float:
        board.push(move)
        opp_color = board.turn
        opp_king_sq = board.king(opp_color)
        if opp_king_sq is None:
            board.pop()
            return 0.0

        attacks_in_zone = 0
        kr, kf = chess.square_rank(opp_king_sq), chess.square_file(opp_king_sq)
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                nr, nf = kr + dr, kf + df
                if 0 <= nr <= 7 and 0 <= nf <= 7:
                    sq = chess.square(nf, nr)
                    attacks_in_zone += len(board.attackers(not opp_color, sq))

        is_check = 1.0 if board.is_check() else 0.0
        board.pop()
        raw_score = attacks_in_zone * 0.15 + is_check * 0.4
        return min(1.0, max(0.0, raw_score))

    def _compute_pawn_dynamism(self, board: chess.Board, move: chess.Move) -> float:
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
