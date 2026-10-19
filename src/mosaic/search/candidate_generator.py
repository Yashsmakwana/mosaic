"""Candidate move proposal engine for MOSAIC search.

Implements Experiment 025 Candidate Generation Taxonomy:
- G0: Existing Baseline (Top-3 Policy Prior + up to 3 naive checks/captures)
- G1: Tactical Forcing Expansion (Checks, Captures, Promotions, Recaptures, Dynamic Priority)
- G2: Defensive Response Expansion (Mating Threat Defense, Hanging Piece Defenses, Interpositions)
- G3: Quiet Tactical Proposal Expansion (Escape Squares, Piece Defenses, Counter-Threats)
- G4: Strategic Quiet Proposal Expansion (Pawn Breaks, King Safety, Central Outposts)
- G5: Combined Ensemble Generator (Multi-Tiered Priority Union with Budget Enforcement)
- G6: Diagnostic Reference Oracle (Offline Reference Upper Bound Only)

All generators guarantee 100% legal moves, deterministic ordering, and strict deduplication.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import chess

from mosaic.search.quiescence import PIECE_VALUES, mvv_lva_score


class GeneratorMode(str, Enum):
    G0 = "G0"  # Baseline
    G1 = "G1"  # Tactical Forcing Expansion
    G2 = "G2"  # Defensive Response Expansion
    G3 = "G3"  # Quiet Tactical Proposal Expansion
    G4 = "G4"  # Strategic Quiet Proposal Expansion
    G5 = "G5"  # Combined Ensemble Generator
    G6 = "G6"  # Diagnostic Reference Oracle


@dataclass
class ProposedCandidate:
    """Candidate move proposal with provenance metadata."""

    move: chess.Move
    source_tag: str
    priority_score: float
    is_forcing: bool = False
    is_defensive: bool = False
    is_quiet: bool = False
    is_policy: bool = False
    is_oracle: bool = False


class CandidateGenerator:
    """Modular candidate move generator for MOSAIC tree search."""

    def __init__(
        self,
        mode: GeneratorMode = GeneratorMode.G0,
        candidate_budget: Optional[int] = None,
        beam_width: int = 3,
        max_tactical_candidates: int = 3,
    ):
        """Initializes candidate generator.

        Args:
            mode: Generator configuration mode (G0 - G6).
            candidate_budget: Optional hard cap K on candidate pool size.
            beam_width: Number of policy moves taken at root (default 3).
            max_tactical_candidates: Max naive forcing moves for G0 (default 3).
        """
        self.mode = GeneratorMode(mode)
        self.candidate_budget = candidate_budget
        self.beam_width = beam_width
        self.max_tactical_candidates = max_tactical_candidates

    def generate(
        self,
        board: chess.Board,
        policy_top_moves: List[Tuple[chess.Move, float]],
        reference_best_uci: Optional[str] = None,
    ) -> List[chess.Move]:
        """Generates ordered candidate moves for given board and policy prior."""
        proposals = self.generate_detailed(board, policy_top_moves, reference_best_uci)
        return [p.move for p in proposals]

    def generate_detailed(
        self,
        board: chess.Board,
        policy_top_moves: List[Tuple[chess.Move, float]],
        reference_best_uci: Optional[str] = None,
    ) -> List[ProposedCandidate]:
        """Generates detailed candidate proposals with provenance metadata."""
        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return []

        if len(legal_moves) == 1:
            m = legal_moves[0]
            return [ProposedCandidate(move=m, source_tag="only_legal", priority_score=10000.0)]

        legal_set = set(legal_moves)

        if self.mode == GeneratorMode.G0:
            proposals = self._generate_g0(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G1:
            proposals = self._generate_g1(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G2:
            proposals = self._generate_g2(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G3:
            proposals = self._generate_g3(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G4:
            proposals = self._generate_g4(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G5:
            proposals = self._generate_g5(board, legal_moves, policy_top_moves)
        elif self.mode == GeneratorMode.G6:
            proposals = self._generate_g6(board, legal_moves, policy_top_moves, reference_best_uci)
        else:
            proposals = self._generate_g0(board, legal_moves, policy_top_moves)

        # Ensure all proposals are legal and strictly deduplicated
        deduped: List[ProposedCandidate] = []
        seen_moves: Set[chess.Move] = set()

        for p in proposals:
            if p.move in legal_set and p.move not in seen_moves:
                deduped.append(p)
                seen_moves.add(p.move)

        # Enforce budget cap K if specified
        if self.candidate_budget is not None and self.candidate_budget > 0:
            deduped = deduped[: self.candidate_budget]

        return deduped

    # -------------------------------------------------------------------------
    # Generator G0: Baseline Reproduction
    # -------------------------------------------------------------------------
    def _generate_g0(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        proposals: List[ProposedCandidate] = []
        seen: Set[chess.Move] = set()

        # 1. Top policy moves
        for m, prob in policy_top_moves[: self.beam_width]:
            if m in board.legal_moves and m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g0_policy",
                        priority_score=prob * 1000.0,
                        is_policy=True,
                    )
                )
                seen.add(m)

        # 2. Forcing checks and captures (naive sorting)
        forcing = [
            m for m in legal_moves
            if (board.is_capture(m) or board.gives_check(m)) and m not in seen
        ]
        forcing.sort(
            key=lambda m: mvv_lva_score(board, m) if board.is_capture(m) else 1000,
            reverse=True,
        )

        for m in forcing[: self.max_tactical_candidates]:
            proposals.append(
                ProposedCandidate(
                    move=m,
                    source_tag="g0_forcing",
                    priority_score=float(mvv_lva_score(board, m) if board.is_capture(m) else 1000),
                    is_forcing=True,
                )
            )
            seen.add(m)

        return proposals

    # -------------------------------------------------------------------------
    # Generator G1: Tactical Forcing Expansion
    # -------------------------------------------------------------------------
    def _generate_g1(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        proposals: List[ProposedCandidate] = []
        seen: Set[chess.Move] = set()

        # 1. Check moves with tactical intelligence
        checks = [m for m in legal_moves if board.gives_check(m)]
        scored_checks: List[Tuple[chess.Move, float]] = []

        for m in checks:
            score = 2500.0
            # Double check or discovered check
            board.push(m)
            opp_in_check = board.is_check()
            opp_evasions = len(list(board.legal_moves))
            board.pop()

            # Checks restricting king mobility
            if opp_evasions <= 2:
                score += 3000.0  # Highly forcing mating net check
            elif opp_evasions <= 4:
                score += 1500.0

            # Capture check
            if board.is_capture(m):
                score += mvv_lva_score(board, m) + 1000.0

            scored_checks.append((m, score))

        scored_checks.sort(key=lambda x: x[1], reverse=True)
        for m, sc in scored_checks:
            proposals.append(
                ProposedCandidate(
                    move=m,
                    source_tag="g1_check",
                    priority_score=sc,
                    is_forcing=True,
                )
            )
            seen.add(m)

        # 2. Captures and Promotions
        captures_promos = [
            m for m in legal_moves
            if (board.is_capture(m) or m.promotion is not None) and m not in seen
        ]
        scored_caps: List[Tuple[chess.Move, float]] = []
        for m in captures_promos:
            sc = float(mvv_lva_score(board, m))
            if m.promotion == chess.QUEEN:
                sc += 4000.0
            elif m.promotion is not None:
                sc += 2000.0
            scored_caps.append((m, sc))

        scored_caps.sort(key=lambda x: x[1], reverse=True)
        for m, sc in scored_caps:
            proposals.append(
                ProposedCandidate(
                    move=m,
                    source_tag="g1_capture",
                    priority_score=sc,
                    is_forcing=True,
                )
            )
            seen.add(m)

        # 3. Forcing Recaptures
        if len(board.move_stack) > 0:
            last_move = board.peek()
            recaptures = [
                m for m in legal_moves
                if m.to_square == last_move.to_square and board.is_capture(m) and m not in seen
            ]
            for m in recaptures:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g1_recapture",
                        priority_score=3500.0,
                        is_forcing=True,
                    )
                )
                seen.add(m)

        # 4. Neural Policy prior moves
        for m, prob in policy_top_moves[: self.beam_width]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g1_policy",
                        priority_score=prob * 800.0,
                        is_policy=True,
                    )
                )
                seen.add(m)

        return proposals

    # -------------------------------------------------------------------------
    # Generator G2: Defensive Response Expansion
    # -------------------------------------------------------------------------
    def _generate_g2(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        proposals: List[ProposedCandidate] = []
        seen: Set[chess.Move] = set()

        turn = board.turn
        opp = not turn

        # 1. Urgent Check Evasions (when in check)
        if board.is_check():
            for m in legal_moves:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g2_check_evasion",
                        priority_score=5000.0 if board.is_capture(m) else 4000.0,
                        is_defensive=True,
                    )
                )
                seen.add(m)
            return proposals

        # 2. Hanging and Under-defended Pieces
        # Scan all friendly pieces under attack
        hanging_proposals: List[Tuple[chess.Move, float]] = []

        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if piece is None or piece.color != turn or piece.piece_type == chess.KING:
                continue

            attackers = list(board.attackers(opp, sq))
            if not attackers:
                continue

            defenders = list(board.attackers(turn, sq))
            val = PIECE_VALUES.get(piece.piece_type, 100)

            # Piece is hanging if no defenders, or attacked by a less valuable piece
            lowest_attacker_val = min(
                (PIECE_VALUES.get(board.piece_type_at(a), 100) for a in attackers),
                default=1000,
            )

            is_in_danger = (len(defenders) == 0) or (lowest_attacker_val < val)
            if is_in_danger:
                urgency = val * 5.0
                # A. Moves of the threatened piece (retreats / counter-attacks)
                for m in legal_moves:
                    if m.from_square == sq and m not in seen:
                        # Bonus if moving to a square not attacked by opponent
                        safe_dest = not board.is_attacked_by(opp, m.to_square)
                        sc = urgency + (1000.0 if safe_dest else 0.0) + (mvv_lva_score(board, m) if board.is_capture(m) else 0.0)
                        hanging_proposals.append((m, sc))

                # B. Defending moves (other friendly pieces moving to defend sq)
                for m in legal_moves:
                    if m.from_square != sq and m not in seen:
                        b_copy = board.copy(stack=False)
                        b_copy.push(m)
                        # Check if m added defense or blocked attack ray
                        if sq in b_copy.attackers(turn, sq) or not b_copy.is_attacked_by(opp, sq):
                            hanging_proposals.append((m, urgency * 0.7))

        hanging_proposals.sort(key=lambda x: x[1], reverse=True)
        for m, sc in hanging_proposals[:6]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g2_hanging_defense",
                        priority_score=sc,
                        is_defensive=True,
                    )
                )
                seen.add(m)

        # 3. Interposition and Ray-Blocking against Friendly King/Queen
        king_sq = board.king(turn)
        if king_sq is not None:
            # Check sliding attacks aimed at king
            for opp_sq in chess.SQUARES:
                opp_piece = board.piece_at(opp_sq)
                if opp_piece and opp_piece.color == opp and opp_piece.piece_type in {chess.BISHOP, chess.ROOK, chess.QUEEN}:
                    ray_bb = chess.between(opp_sq, king_sq)
                    if ray_bb:
                        for m in legal_moves:
                            if ((1 << m.to_square) & ray_bb) and m not in seen:
                                proposals.append(
                                    ProposedCandidate(
                                        move=m,
                                        source_tag="g2_interposition",
                                        priority_score=2800.0,
                                        is_defensive=True,
                                    )
                                )
                                seen.add(m)

        # 4. Neural Policy prior moves
        for m, prob in policy_top_moves[: self.beam_width]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g2_policy",
                        priority_score=prob * 1000.0,
                        is_policy=True,
                    )
                )
                seen.add(m)

        return proposals

    # -------------------------------------------------------------------------
    # Generator G3: Quiet Tactical Proposal Expansion
    # -------------------------------------------------------------------------
    def _generate_g3(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        proposals: List[ProposedCandidate] = []
        seen: Set[chess.Move] = set()

        turn = board.turn
        opp = not turn

        # 1. Non-capturing, non-checking moves attacking enemy Queen or Rook (Counter-threats)
        counter_threats: List[Tuple[chess.Move, float]] = []
        for m in legal_moves:
            if not board.is_capture(m) and not board.gives_check(m):
                # Check if m attacks opponent Queen or Rook
                b_child = board.copy(stack=False)
                b_child.push(m)
                attacked_opp_pieces = []
                for sq in chess.SQUARES:
                    p = b_child.piece_at(sq)
                    if p and p.color == opp and p.piece_type in {chess.QUEEN, chess.ROOK}:
                        if b_child.is_attacked_by(turn, sq):
                            attacked_opp_pieces.append(p.piece_type)

                if attacked_opp_pieces:
                    sc = 3000.0 if chess.QUEEN in attacked_opp_pieces else 1800.0
                    counter_threats.append((m, sc))

        counter_threats.sort(key=lambda x: x[1], reverse=True)
        for m, sc in counter_threats[:4]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g3_counter_threat",
                        priority_score=sc,
                        is_quiet=True,
                    )
                )
                seen.add(m)

        # 2. Escape Square Creation for Trapped Pieces (Pawn levers opening diagonals/files)
        pawn_flight_moves: List[chess.Move] = []
        for m in legal_moves:
            p = board.piece_at(m.from_square)
            if p and p.piece_type == chess.PAWN and not board.is_capture(m) and not board.gives_check(m):
                # Pawn moves in king's vicinity (e.g., h3/a3 or h6/a6 luft)
                king_sq = board.king(turn)
                if king_sq is not None and chess.square_distance(m.from_square, king_sq) <= 2:
                    pawn_flight_moves.append(m)

        for m in pawn_flight_moves[:3]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g3_flight_square",
                        priority_score=1500.0,
                        is_quiet=True,
                    )
                )
                seen.add(m)

        # 3. Policy Top Moves
        for m, prob in policy_top_moves[: self.beam_width]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g3_policy",
                        priority_score=prob * 1000.0,
                        is_policy=True,
                    )
                )
                seen.add(m)

        return proposals

    # -------------------------------------------------------------------------
    # Generator G4: Strategic Quiet Proposal Expansion
    # -------------------------------------------------------------------------
    def _generate_g4(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        proposals: List[ProposedCandidate] = []
        seen: Set[chess.Move] = set()

        turn = board.turn
        opp = not turn

        # 1. Castling (King safety)
        for m in legal_moves:
            if board.is_castling(m) and m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g4_castling",
                        priority_score=3500.0,
                        is_quiet=True,
                    )
                )
                seen.add(m)

        # 2. Pawn Breaks (Pawn advances attacking enemy pawn structure)
        pawn_breaks: List[chess.Move] = []
        for m in legal_moves:
            p = board.piece_at(m.from_square)
            if p and p.piece_type == chess.PAWN and not board.is_capture(m) and m not in seen:
                # Does advancing the pawn attack an enemy pawn?
                attacks = board.attacks(m.to_square)
                opp_pawns = board.pawns & board.occupied_co[opp]
                if attacks & opp_pawns:
                    pawn_breaks.append(m)

        for m in pawn_breaks[:3]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g4_pawn_break",
                        priority_score=2200.0,
                        is_quiet=True,
                    )
                )
                seen.add(m)

        # 3. Central Knight / Bishop Outposts
        central_squares = {chess.D4, chess.E4, chess.D5, chess.E5, chess.C4, chess.C5, chess.F4, chess.F5}
        for m in legal_moves:
            p = board.piece_at(m.from_square)
            if p and p.piece_type in {chess.KNIGHT, chess.BISHOP} and m.to_square in central_squares:
                if not board.is_attacked_by(opp, m.to_square) and m not in seen:
                    proposals.append(
                        ProposedCandidate(
                            move=m,
                            source_tag="g4_piece_activation",
                            priority_score=1800.0,
                            is_quiet=True,
                        )
                    )
                    seen.add(m)

        # 4. Neural Policy prior moves
        for m, prob in policy_top_moves[: self.beam_width]:
            if m not in seen:
                proposals.append(
                    ProposedCandidate(
                        move=m,
                        source_tag="g4_policy",
                        priority_score=prob * 1000.0,
                        is_policy=True,
                    )
                )
                seen.add(m)

        return proposals

    # -------------------------------------------------------------------------
    # Generator G5: Combined Multi-Tier Ensemble Generator
    # -------------------------------------------------------------------------
    def _generate_g5(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
    ) -> List[ProposedCandidate]:
        """Hierarchical multi-tiered union of G1, G2, G3, G4 proposals with strict deduplication."""
        candidates_by_tier: Dict[int, List[ProposedCandidate]] = {1: [], 2: [], 3: [], 4: [], 5: []}
        seen: Set[chess.Move] = set()

        # If in check, check evasions take absolute priority (Tier 1)
        if board.is_check():
            for m in legal_moves:
                sc = 5000.0 if board.is_capture(m) else 4000.0
                candidates_by_tier[1].append(
                    ProposedCandidate(move=m, source_tag="g5_evasion", priority_score=sc, is_defensive=True)
                )
                seen.add(m)

        # Tier 2: High-Value Forcing Moves (Checks, Promotions, High MVV-LVA Captures)
        checks = [m for m in legal_moves if board.gives_check(m) and m not in seen]
        checks.sort(key=lambda m: mvv_lva_score(board, m) if board.is_capture(m) else 1500, reverse=True)
        for m in checks[:4]:
            candidates_by_tier[2].append(
                ProposedCandidate(move=m, source_tag="g5_check", priority_score=3000.0, is_forcing=True)
            )
            seen.add(m)

        captures = [m for m in legal_moves if board.is_capture(m) and m not in seen]
        captures.sort(key=lambda m: mvv_lva_score(board, m), reverse=True)
        for m in captures[:4]:
            candidates_by_tier[2].append(
                ProposedCandidate(
                    move=m, source_tag="g5_capture", priority_score=2500.0 + mvv_lva_score(board, m), is_forcing=True
                )
            )
            seen.add(m)

        # Tier 3: Neural Policy Prior (Top-3 moves)
        for m, prob in policy_top_moves[: self.beam_width]:
            if m not in seen:
                candidates_by_tier[3].append(
                    ProposedCandidate(move=m, source_tag="g5_policy", priority_score=prob * 2000.0, is_policy=True)
                )
                seen.add(m)

        # Tier 4: Defensive Responses & Quiet Tactical Defenses (Hanging pieces, counter-threats)
        g2_props = self._generate_g2(board, legal_moves, policy_top_moves)
        for p in g2_props:
            if p.move not in seen and p.is_defensive:
                candidates_by_tier[4].append(
                    ProposedCandidate(move=p.move, source_tag="g5_defense", priority_score=p.priority_score, is_defensive=True)
                )
                seen.add(p.move)

        g3_props = self._generate_g3(board, legal_moves, policy_top_moves)
        for p in g3_props:
            if p.move not in seen and p.is_quiet:
                candidates_by_tier[4].append(
                    ProposedCandidate(move=p.move, source_tag="g5_quiet_tactical", priority_score=p.priority_score, is_quiet=True)
                )
                seen.add(p.move)

        # Tier 5: Strategic Quiet Proposals (Pawn breaks, castling, piece activation)
        g4_props = self._generate_g4(board, legal_moves, policy_top_moves)
        for p in g4_props:
            if p.move not in seen and p.is_quiet:
                candidates_by_tier[5].append(
                    ProposedCandidate(move=p.move, source_tag="g5_strategic", priority_score=p.priority_score, is_quiet=True)
                )
                seen.add(p.move)

        # Assemble prioritized list
        combined: List[ProposedCandidate] = []
        for tier in [1, 2, 3, 4, 5]:
            # Sort within tier by priority_score
            tier_list = candidates_by_tier[tier]
            tier_list.sort(key=lambda x: x.priority_score, reverse=True)
            combined.extend(tier_list)

        return combined

    # -------------------------------------------------------------------------
    # Generator G6: Diagnostic Reference Oracle (Offline Upper Bound Only)
    # -------------------------------------------------------------------------
    def _generate_g6(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
        policy_top_moves: List[Tuple[chess.Move, float]],
        reference_best_uci: Optional[str] = None,
    ) -> List[ProposedCandidate]:
        proposals = self._generate_g5(board, legal_moves, policy_top_moves)
        if reference_best_uci:
            try:
                ref_move = chess.Move.from_uci(reference_best_uci)
                if ref_move in board.legal_moves:
                    existing_moves = {p.move for p in proposals}
                    if ref_move not in existing_moves:
                        proposals.insert(
                            0,
                            ProposedCandidate(
                                move=ref_move,
                                source_tag="g6_oracle_best",
                                priority_score=99999.0,
                                is_oracle=True,
                            ),
                        )
            except Exception:
                pass
        return proposals
