"""MOSAIC EXP-034: Safety-First Quality-Diversity, Selective Search & Sequential Attribution Engine.

Implements:
1. Component A: Two-Tier Tactical-Risk Qualification (Hard SEE + Mate-1 Prohibition, Calibrated Logistic Risk)
2. Component B: 2D Behavioral MAP-Elites Grid (King-Attack Intensity vs. Pawn-Structure Dynamism, Anti-Cyclic Penalty)
3. Component C: Adaptive Value-of-Computation (VoC) Search Scheduling
4. Component D: Selective Search Extensions (Null Move Pruning R=2, Late Move Reductions R=1)
5. Component E: Sequential Game-Level Counterfactual Attribution & Persistent Adaptation
6. Modular 10-Arm Configuration Matrix (Arms A through J)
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

logger = get_logger("mosaic.exp034.engine")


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
class SequentialAttributionState:
    """Persistent game-level attribution state adapted across moves and complete games."""

    tau_risk: float = 0.35
    current_k_priors: int = 8
    gamma_diversity: float = 25.0
    voc_volatility_weight: float = 2.0
    game_move_records: List[Dict[str, Any]] = field(default_factory=list)
    cumulative_blunders: int = 0
    games_played: int = 0

    def record_decision(
        self,
        board: chess.Board,
        move: chess.Move,
        cand_pool: List[chess.Move],
        score: float,
        soft_risk: float,
        alloc_ms: float,
    ) -> None:
        self.game_move_records.append(
            {
                "fen": board.fen(),
                "move_uci": move.uci(),
                "cand_count": len(cand_pool),
                "cand_ucis": [m.uci() for m in cand_pool],
                "score_cp": score,
                "soft_risk": soft_risk,
                "alloc_ms": alloc_ms,
            }
        )

    def apply_game_feedback(
        self,
        game_result: float,  # 1.0 for win, 0.5 for draw, 0.0 for loss
        game_blunders: int = 0,
    ) -> Dict[str, Any]:
        """Updates persistent parameters based on game-level outcomes."""
        self.games_played += 1
        self.cumulative_blunders += game_blunders

        adjustments = {}
        if game_blunders > 0 or game_result == 0.0:
            # Game suffered tactical degradation: tighten safety and expand generation
            self.tau_risk = max(0.20, self.tau_risk * 0.90)
            self.current_k_priors = min(16, self.current_k_priors + 2)
            self.voc_volatility_weight = min(3.0, self.voc_volatility_weight + 0.2)
            adjustments = {
                "action": "tighten_safety",
                "tau_risk": self.tau_risk,
                "k_priors": self.current_k_priors,
            }
        else:
            # Favorable or clean game: gradual decay toward equilibrium
            self.tau_risk = min(0.35, self.tau_risk * 1.05)
            self.current_k_priors = max(8, self.current_k_priors - 1)
            adjustments = {
                "action": "decay_to_norm",
                "tau_risk": self.tau_risk,
                "k_priors": self.current_k_priors,
            }

        # Clear active game records for next game
        self.game_move_records.clear()
        return adjustments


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

        local_rng = rng or random.Random(42)
        cells = list(self.grid.keys())
        elites = [self.grid[c] for c in cells]

        # Prioritize non-leader elite if within strict tolerance
        scored_elites = []
        for e in elites:
            score = e.fitness + (novelty_weight if e.move != root_leader_move else 0.0)
            scored_elites.append((score, e))

        scored_elites.sort(key=lambda x: x[0], reverse=True)
        return scored_elites[0][1]


class MosaicSafetyFirstEngine:
    """EXP-034 Production-Grade Safety-First Engine supporting Arms A through J."""

    def __init__(
        self,
        arm_id: str = "Arm_J",
        min_budget_ms: float = 300.0,
        seed: int = 42,
    ):
        self.arm_id = arm_id
        self.min_budget_ms = min_budget_ms
        self.seed = seed
        self.rng = random.Random(seed)

        # 1. Configurable Arm Flags
        self._configure_arm_parameters()

        # 2. Core Prime Modules
        self.device = torch.device("cpu")
        self.evaluator = PrimeNeuralEvaluator.from_checkpoint(
            checkpoint_path=Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt"),
            device=self.device,
            neural_weight_cp=self.neural_weight_cp,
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

        # 3. Sequential Attribution State
        self.seq_state = SequentialAttributionState(
            tau_risk=self.risk_threshold,
            current_k_priors=self.candidate_k,
            gamma_diversity=self.diversity_weight,
        )

    def _configure_arm_parameters(self) -> None:
        """Sets engine parameters based on preregistered Arm specifications."""
        arm = self.arm_id
        if arm == "Arm_A":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = False
            self.use_map_elites = False
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 1.0
            self.diversity_weight = 0.0
        elif arm == "Arm_B":
            self.neural_weight_cp = 0.0
            self.use_safety_gate = False
            self.use_map_elites = False
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 1.0
            self.diversity_weight = 0.0
        elif arm == "Arm_C":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = False
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 0.0
        elif arm == "Arm_D":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = False
            self.use_map_elites = True
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 1.0
            self.diversity_weight = 25.0
        elif arm == "Arm_E":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        elif arm == "Arm_F":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = True
            self.use_selective_search = False
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        elif arm == "Arm_G":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = False
            self.use_selective_search = True
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        elif arm == "Arm_H":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = True
            self.use_selective_search = True
            self.use_sequential_attribution = False
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        elif arm == "Arm_I":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = False
            self.use_selective_search = False
            self.use_sequential_attribution = True
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        elif arm == "Arm_J":
            self.neural_weight_cp = 100.0
            self.use_safety_gate = True
            self.use_map_elites = True
            self.use_voc = True
            self.use_selective_search = True
            self.use_sequential_attribution = True
            self.candidate_k = 8
            self.risk_threshold = 0.35
            self.diversity_weight = 25.0
        else:
            raise ValueError(f"Unknown arm_id: {arm}")

    # =========================================================================
    # COMPONENT A: Two-Tier Tactical-Risk Qualification
    # =========================================================================
    def _evaluate_two_tier_risk(
        self, board: chess.Board, move: chess.Move
    ) -> Tuple[float, float, bool]:
        """Tier 1: Deterministic checks (Mate-1, severe SEE).
        Tier 2: Calibrated logistic drop probability.
        """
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

        is_prohibited = hard_risk >= 1.0
        return hard_risk, soft_risk, is_prohibited

    # =========================================================================
    # COMPONENT B: 2D Behavioral MAP-Elites Grid
    # =========================================================================
    def _compute_king_pressure(self, board: chess.Board, move: chess.Move) -> float:
        """Measures tactical pressure exerted on enemy king zone."""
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
        """Measures pawn activity, breaks, and passed pawn advancement."""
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

    # =========================================================================
    # COMPONENT C: Value of Computation (VoC) Allocation
    # =========================================================================
    def _allocate_voc(
        self,
        candidates: List[CandidateProfile],
        total_budget_ms: float,
        tau_risk: float,
    ) -> List[float]:
        """Calculates candidate-level VoC time allocation based on flip probability."""
        if not candidates:
            return []

        if not self.use_voc:
            per_cand = max(15.0, total_budget_ms / len(candidates))
            return [per_cand] * len(candidates)

        voc_scores = []
        best_prior = max(c.prior_prob for c in candidates)

        weight = self.seq_state.voc_volatility_weight
        for c in candidates:
            gap = max(0.0, best_prior - c.prior_prob)
            flip_prob = math.exp(-gap * 3.0)
            volatility_weight = 1.0 + weight * c.soft_risk
            voc = flip_prob * volatility_weight
            voc_scores.append(max(0.05, voc))

        sum_voc = sum(voc_scores)
        base_time = min(25.0, total_budget_ms / (len(candidates) * 2.0))
        distributable = max(0.0, total_budget_ms - len(candidates) * base_time)

        allocations = [
            base_time + distributable * (voc / sum_voc) for voc in voc_scores
        ]
        return allocations

    # =========================================================================
    # COMPONENT D: Selective Search (NMP & LMR)
    # =========================================================================
    def _search_candidate_selective(
        self,
        board: chess.Board,
        cand_move: chess.Move,
        cand_deadline: float,
        root_leader_score: float,
    ) -> Tuple[float, int, int]:
        """Searches candidate move with selective Null Move Pruning and Late Move Reductions."""
        board.push(cand_move)
        v_static = self.evaluator.evaluate(board)
        qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)
        qs = qs_res[0]
        nodes_searched = 1

        # Check for Null Move Pruning applicability
        # Conditions: selective search enabled, not in check, moving side has non-pawn material
        if self.use_selective_search and not board.is_check():
            has_major_or_minor = any(
                board.pieces(pt, board.turn)
                for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
            )
            if has_major_or_minor:
                # Execute Null Move Pruning with reduction R=2
                board.push(chess.Move.null())
                null_eval = -self.evaluator.evaluate(board)
                nodes_searched += 1
                board.pop()

                # If opponent score after passing is terrible for them, cutoff!
                if -null_eval <= root_leader_score - 150.0:
                    board.pop()
                    return -null_eval, 2, nodes_searched

        # Search opponent replies with Late Move Reductions (LMR)
        opp_min = MATE_SCORE
        legal_replies = list(board.legal_moves)

        for i, opp_m in enumerate(legal_replies[:8]):
            if time.perf_counter() >= cand_deadline:
                break

            # LMR check: For late quiet moves (i >= 3), apply reduction R=1
            is_tactical = (
                board.is_capture(opp_m)
                or board.gives_check(opp_m)
                or opp_m.promotion is not None
            )

            board.push(opp_m)
            nodes_searched += 1

            if self.use_selective_search and i >= 3 and not is_tactical:
                # Reduced search: static evaluation
                opp_v = -self.evaluator.evaluate(board)
                # If reduced search hints at refutation (threatens alpha), re-search
                if opp_v < opp_min and opp_v < root_leader_score:
                    opp_v = -self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)[0]
            else:
                opp_v = -self.evaluator.evaluate(board)

            if opp_v < opp_min:
                opp_min = opp_v

            board.pop()

        board.pop()

        search_val = -opp_min if opp_min < MATE_SCORE else -qs
        return search_val, 2, nodes_searched

    # =========================================================================
    # CORE MOVE SELECTION ENTRY POINT
    # =========================================================================
    def select_move(
        self,
        board: chess.Board,
        explicit_budget_ms: Optional[float] = None,
        game_history: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Selects a move from board using the configured engine arm."""
        start_time = time.perf_counter()

        if board.is_game_over() or not list(board.legal_moves):
            return {
                "move_uci": None,
                "score_cp": 0.0,
                "depth_reached": 0,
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
            self.seq_state.current_k_priors
            if self.use_sequential_attribution
            else self.candidate_k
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
        tau = (
            self.seq_state.tau_risk
            if self.use_sequential_attribution
            else self.risk_threshold
        )

        qualified_candidates: List[CandidateProfile] = []
        for c in candidates:
            hard_risk, soft_risk, is_prohibited = self._evaluate_two_tier_risk(
                board, c.move
            )
            c.hard_risk = hard_risk
            c.soft_risk = soft_risk

            if self.use_safety_gate:
                if is_prohibited:
                    c.is_qualified = False
                    continue
                if soft_risk > tau:
                    c.is_qualified = False
                    continue

            qualified_candidates.append(c)

        if not qualified_candidates:
            # Fallback to safest available candidate
            qualified_candidates = [
                min(candidates, key=lambda x: (x.hard_risk, x.soft_risk))
            ]

        # 3. Value-of-Computation Allocation
        remaining_ms = max(50.0, (deadline - time.perf_counter()) * 1000.0 - 25.0)
        time_allocations = self._allocate_voc(qualified_candidates, remaining_ms, tau)

        # 4. Search on Qualified Candidates
        total_nodes = 0
        root_leader_score = -1e9
        root_leader_move = qualified_candidates[0].move

        for c, alloc_ms in zip(qualified_candidates, time_allocations):
            if time.perf_counter() >= deadline - 0.015:
                break

            cand_deadline = min(
                deadline - 0.010, time.perf_counter() + alloc_ms / 1000.0
            )

            if self.use_selective_search:
                score, depth, nodes = self._search_candidate_selective(
                    board, c.move, cand_deadline, root_leader_score
                )
            else:
                # Classical 2-ply search without selective pruning
                board.push(c.move)
                qs_res = self.quiescence.search(board, -MATE_SCORE, MATE_SCORE)
                qs = qs_res[0]
                opp_min = MATE_SCORE
                nodes = 1
                for opp_m in list(board.legal_moves)[:8]:
                    board.push(opp_m)
                    opp_v = -self.evaluator.evaluate(board)
                    if opp_v < opp_min:
                        opp_min = opp_v
                    board.pop()
                    nodes += 1
                    if time.perf_counter() >= cand_deadline:
                        break
                board.pop()
                score = -opp_min if opp_min < MATE_SCORE else -qs
                depth = 2

            c.search_score = score
            c.search_depth = depth
            c.nodes_searched = nodes
            total_nodes += nodes

            if c.search_score > root_leader_score:
                root_leader_score = c.search_score
                root_leader_move = c.move

        # 5. Strategic Selection (MAP-Elites vs Argmax)
        soundness_cutoff = root_leader_score - 35.0

        if not self.use_map_elites or self.arm_id in ("Arm_A", "Arm_B", "Arm_C"):
            # Pure argmax selection
            selected_cand = max(qualified_candidates, key=lambda c: c.search_score)
        else:
            # 2D MAP-Elites grid selection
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

        # 6. Sequential Attribution Logging
        if self.use_sequential_attribution:
            self.seq_state.record_decision(
                board=board,
                move=selected_cand.move,
                cand_pool=[c.move for c in qualified_candidates],
                score=selected_cand.search_score,
                soft_risk=selected_cand.soft_risk,
                alloc_ms=elapsed_ms,
            )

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
