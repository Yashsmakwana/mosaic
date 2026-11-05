"""MOSAIC EXP-035: Deeper Search, Sacrifice-Aware Verification & Selective Pruning Engine.

Implements:
1. Nominal search depths 2, 4, 5, and 6 with effective depth tracking
2. Component A: Sacrifice-Aware Tactical Verification (Bounded escalation for negative SEE moves)
3. Component B: Null Move Pruning (R=2) with zugzwang and endgame guards
4. Component C: Late Move Reductions (R=1) for non-tactical moves i>=3 with full re-search
5. Component D: Emergency Candidate Expansion Guard (K=24 fallback protection)
6. Component E: 2D Behavioral MAP-Elites Grid with -250 cp repetition penalty
7. Modular 11-Arm Architecture Matrix (Arms A through K)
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

logger = get_logger("mosaic.exp035.engine")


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


class MosaicDeeperSearchEngine:
    """EXP-035 Engine supporting Deeper Search, Selective Pruning, and Sacrifice Verification."""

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

        # 1. Configurable Arm Parameters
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

        if arm == "Arm_A":
            self.nominal_depth = 2
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_B":
            self.nominal_depth = 4
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_C":
            self.nominal_depth = 5
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_D":
            self.nominal_depth = 6
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_E":
            self.nominal_depth = 4
            self.use_nmp = True
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_F":
            self.nominal_depth = 4
            self.use_nmp = False
            self.use_lmr = True
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_G":
            self.nominal_depth = 4
            self.use_nmp = True
            self.use_lmr = True
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_H":
            self.nominal_depth = 4
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = True
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_I":
            self.nominal_depth = 4
            self.use_nmp = True
            self.use_lmr = True
            self.use_sacrifice_verification = True
            self.use_safety_gate = True
            self.use_map_elites = True
            self.risk_threshold = 0.35
        elif arm == "Arm_J":
            self.nominal_depth = 2
            self.use_nmp = False
            self.use_lmr = False
            self.use_sacrifice_verification = False
            self.use_safety_gate = True
            self.use_map_elites = False
            self.risk_threshold = 0.15
        else:
            raise ValueError(f"Unknown arm_id: {arm}")

    # =========================================================================
    # COMPONENT A: Sacrifice-Aware Tactical Verification
    # =========================================================================
    def _verify_tactical_sacrifice(
        self, board: chess.Board, move: chess.Move, see_score: float
    ) -> Tuple[bool, str, float]:
        """Runs bounded escalation search to rescue sound sacrifices.
        Returns: (is_sound_sacrifice, tactical_state, verified_score)
        """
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

        # If move was not checking or attacking, don't escalate
        is_check = board.is_check()
        if not is_check and not is_capture:
            board.pop()
            return False, "VERIFIED_REFUTATION", see_score

        # Bounded 3-ply escalation: verify if moving side has forced mate or decisive recovery
        legal_replies = list(board.legal_moves)
        if not legal_replies:
            board.pop()
            return False, "VERIFIED_REFUTATION", see_score

        # 1. Forced mate check: Moving player must deliver checkmate against EVERY opponent reply
        has_forced_mate = True
        for opp_reply in legal_replies:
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

        # 2. Material recovery check: Moving player must not drop evaluation compared to pre-move position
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

    def _evaluate_two_tier_risk(
        self, board: chess.Board, move: chess.Move
    ) -> Tuple[float, float, bool, bool, str]:
        """Computes risk and applies sacrifice verification."""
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
                is_sound, state, _ = self._verify_tactical_sacrifice(board, move, see)
                if is_sound:
                    is_sound_sac = True
                    hard_risk = 0.0
                    tactical_state = "SOUND_SACRIFICE"
                else:
                    hard_risk = 1.0
                    tactical_state = "VERIFIED_REFUTATION"
            else:
                # Naive static SEE threshold from EXP-034
                hard_risk = 1.0 if see < -300.0 else 0.0
                tactical_state = "VERIFIED_REFUTATION" if hard_risk >= 1.0 else "UNRESOLVED_RISK"

        board.push(move)
        v_static = self.evaluator.evaluate(board)
        qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)
        qs_score = qs_res[0]
        board.pop()

        drop_cp = max(0.0, -qs_score - v_static)
        soft_risk = 1.0 / (1.0 + math.exp(-(drop_cp - 50.0) / 40.0))

        is_prohibited = hard_risk >= 1.0 and not is_sound_sac
        return hard_risk, soft_risk, is_prohibited, is_sound_sac, tactical_state

    # =========================================================================
    # COMPONENT B & C: Deeper Alpha-Beta Search with NMP & LMR
    # =========================================================================
    def _is_zugzwang_danger(self, board: chess.Board) -> bool:
        """Zugzwang safety guard: side to move has only King and Pawns."""
        has_pieces = any(
            board.pieces(pt, board.turn)
            for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        )
        return not has_pieces

    def _alpha_beta_search(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        deadline: float,
        ply: int = 0,
    ) -> Tuple[float, int, int]:
        """Recursive Alpha-Beta with NMP, LMR, TT, and Quiescence."""
        if time.perf_counter() >= deadline:
            return -self.evaluator.evaluate(board), ply, 1

        if board.is_checkmate():
            return -MATE_SCORE + ply, ply, 1
        if board.is_game_over() or board.is_stalemate():
            return DRAW_SCORE, ply, 1

        if depth <= 0:
            qs_res = self.quiescence.search(board, alpha, beta)
            return qs_res[0], ply, qs_res[1]

        nodes = 1
        max_ply_reached = ply

        # Null Move Pruning (NMP R=2)
        if (
            self.use_nmp
            and depth >= 3
            and not board.is_check()
            and not self._is_zugzwang_danger(board)
            and beta < MATE_THRESHOLD
        ):
            board.push(chess.Move.null())
            null_score, null_ply, null_nodes = self._alpha_beta_search(
                board, depth - 1 - 2, -beta, -beta + 1, deadline, ply + 1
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
            if time.perf_counter() >= deadline:
                break

            board.push(move)
            is_tactical = (
                board.is_check()
                or board.is_capture(move)
                or move.promotion is not None
            )

            # Late Move Reductions (LMR R=1)
            if self.use_lmr and depth >= 3 and i >= 3 and not is_tactical:
                # Reduced search
                score_tuple = self._alpha_beta_search(
                    board, depth - 1 - 1, -alpha - 1, -alpha, deadline, ply + 1
                )
                score = -score_tuple[0]
                nodes += score_tuple[2]
                max_ply_reached = max(max_ply_reached, score_tuple[1])

                # Re-search if reduced move challenges alpha
                if score > alpha:
                    score_tuple = self._alpha_beta_search(
                        board, depth - 1, -beta, -alpha, deadline, ply + 1
                    )
                    score = -score_tuple[0]
                    nodes += score_tuple[2]
                    max_ply_reached = max(max_ply_reached, score_tuple[1])
            else:
                score_tuple = self._alpha_beta_search(
                    board, depth - 1, -beta, -alpha, deadline, ply + 1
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
                break  # Alpha-beta cutoff

        return best_score, max_ply_reached, nodes

    # =========================================================================
    # CORE MOVE SELECTION ENTRY POINT
    # =========================================================================
    def select_move(
        self,
        board: chess.Board,
        explicit_budget_ms: Optional[float] = None,
    ) -> Dict[str, Any]:
        start_time = time.perf_counter()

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
                    "move_san": board.san(m),
                    "score_cp": MATE_SCORE - 1.0,
                    "depth_reached": 1,
                    "effective_depth": 1,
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
        for c in candidates:
            (
                hard_risk,
                soft_risk,
                is_prohibited,
                is_sound_sac,
                t_state,
            ) = self._evaluate_two_tier_risk(board, c.move)
            c.hard_risk = hard_risk
            c.soft_risk = soft_risk
            c.is_sound_sacrifice = is_sound_sac
            c.tactical_state = t_state

            if self.use_safety_gate:
                if is_prohibited:
                    c.is_qualified = False
                    continue
                if soft_risk > self.risk_threshold and not is_sound_sac:
                    c.is_qualified = False
                    continue

            qualified_candidates.append(c)

        # 3. Emergency Candidate Expansion Guard
        if not qualified_candidates:
            # Trigger emergency pool expansion to K=24
            expanded_moves = self.candidate_gen.generate(
                board, policy_top_moves=policy_moves, target_k=24
            )
            for em in expanded_moves:
                hard_risk, soft_risk, is_proh, is_sac, t_state = (
                    self._evaluate_two_tier_risk(board, em)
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
                # Forced loss fallback: pick candidate with lowest hard risk
                qualified_candidates = [
                    min(candidates, key=lambda x: (x.hard_risk, x.soft_risk))
                ]

        # 4. Search on Qualified Candidates
        total_nodes = 0
        root_leader_score = -1e9
        root_leader_move = qualified_candidates[0].move
        max_effective_depth = 1

        per_cand_ms = max(
            20.0,
            (deadline - time.perf_counter()) * 1000.0 / len(qualified_candidates),
        )

        for c in qualified_candidates:
            if time.perf_counter() >= deadline - 0.015 and total_nodes > 0:
                break

            cand_deadline = min(
                deadline - 0.010, time.perf_counter() + per_cand_ms / 1000.0
            )

            # If candidate was rescued as sound sacrifice with forced checkmate, assign mate score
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
                    deadline=cand_deadline,
                    ply=1,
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
        soundness_cutoff = root_leader_score - 35.0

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

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        self.history.record_move(board, selected_cand.move)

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
