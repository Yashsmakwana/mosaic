"""Lightweight position and state feature extractor.

Computes objective, hypothesis-neutral structural, positional, and tactical
metrics directly from chess.Board states in sub-millisecond execution time,
without requiring neural specialist or engine subprocess evaluation.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import chess

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = {
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
}


@dataclass
class LightweightStateFeatures:
    """Rich structural, tactical, and strategic state features for a chess position."""
    # Phase & General Complexity
    ply: int
    game_phase: str  # "opening", "early_middlegame", "late_middlegame", "endgame"
    legal_moves_count: int
    is_check: bool
    is_game_over: bool

    # Material Configuration
    material_balance: int  # White - Black material in pawn points
    total_non_pawn_material: int
    queens_count: int
    rooks_count: int
    bishops_count: int
    knights_count: int
    pawns_count: int
    has_bishop_pair_white: bool
    has_bishop_pair_black: bool
    opposite_colored_bishops: bool

    # Pawn Structure
    pawn_islands_white: int
    pawn_islands_black: int
    isolated_pawns_total: int
    doubled_pawns_total: int
    passed_pawns_white: int
    passed_pawns_black: int
    central_pawn_tension: int
    open_files_count: int
    semi_open_files_count: int
    pawn_structure_archetype: str

    # Tactical Density & Space
    tactical_tension_score: int  # Captures + checks + attacks
    hanging_pieces_white: int
    hanging_pieces_black: int
    center_control_white: int
    center_control_black: int
    king_exposure_white: int
    king_exposure_black: int
    space_advantage_white: int

    # Rarity & Asymmetry
    material_asymmetry: int
    unusual_state_score: float

    def to_vector(self) -> List[float]:
        """Convert state features into a normalized float vector for clustering and distance."""
        phase_num = {"opening": 0.0, "early_middlegame": 0.33, "late_middlegame": 0.66, "endgame": 1.0}.get(self.game_phase, 0.5)
        return [
            phase_num,
            min(1.0, self.ply / 80.0),
            min(1.0, self.legal_moves_count / 60.0),
            1.0 if self.is_check else 0.0,
            max(-1.0, min(1.0, self.material_balance / 10.0)),
            min(1.0, self.total_non_pawn_material / 62.0),
            min(1.0, self.queens_count / 2.0),
            min(1.0, self.rooks_count / 4.0),
            min(1.0, (self.bishops_count + self.knights_count) / 8.0),
            min(1.0, self.pawns_count / 16.0),
            1.0 if self.opposite_colored_bishops else 0.0,
            min(1.0, (self.pawn_islands_white + self.pawn_islands_black) / 8.0),
            min(1.0, self.isolated_pawns_total / 6.0),
            min(1.0, self.doubled_pawns_total / 4.0),
            min(1.0, (self.passed_pawns_white + self.passed_pawns_black) / 6.0),
            min(1.0, self.central_pawn_tension / 6.0),
            min(1.0, (self.open_files_count + self.semi_open_files_count) / 8.0),
            min(1.0, self.tactical_tension_score / 15.0),
            min(1.0, (self.hanging_pieces_white + self.hanging_pieces_black) / 4.0),
            min(1.0, (self.center_control_white + self.center_control_black) / 20.0),
            min(1.0, self.king_exposure_white / 8.0),
            min(1.0, self.king_exposure_black / 8.0),
            min(1.0, self.material_asymmetry / 10.0),
            min(1.0, self.unusual_state_score / 5.0),
        ]


def _count_pawn_islands(board: chess.Board, color: chess.Color) -> int:
    """Count contiguous groups of files occupied by pawns of the given color."""
    files_with_pawns = set()
    for sq in board.pieces(chess.PAWN, color):
        files_with_pawns.add(chess.square_file(sq))

    if not files_with_pawns:
        return 0

    islands = 0
    in_island = False
    for f in range(8):
        if f in files_with_pawns:
            if not in_island:
                islands += 1
                in_island = True
        else:
            in_island = False
    return islands


def _classify_pawn_structure(
    board: chess.Board,
    wp_count: int,
    bp_count: int,
    open_f: int,
    tension: int,
) -> str:
    """Classify the macro pawn structure archetype."""
    w_pawns = set(board.pieces(chess.PAWN, chess.WHITE))
    b_pawns = set(board.pieces(chess.PAWN, chess.BLACK))

    if wp_count + bp_count <= 6:
        return "endgame_pawn_skeleton"

    has_e4 = chess.E4 in w_pawns
    has_d4 = chess.D4 in w_pawns
    has_e5 = chess.E5 in b_pawns
    has_d5 = chess.D5 in b_pawns
    has_c5 = chess.C5 in b_pawns

    if has_e4 and has_d5 and not has_d4:
        return "french_caro_structure"
    if has_e4 and has_c5 and not has_e5:
        return "sicilian_structure"
    if has_d4 and has_e5 and not has_d5:
        return "kings_indian_structure"
    if has_e4 and has_e5 and has_d4 and has_d5:
        return "closed_center_chain"
    if tension >= 2:
        return "central_tension_dynamic"
    if open_f >= 2:
        return "open_files_fluid"
    if wp_count == bp_count and not has_d4 and not has_d5:
        return "symmetrical_center"

    return "complex_flexible"


class LightweightStateFeatureExtractor:
    """Extracts lightweight state features from chess.Board positions."""

    @staticmethod
    def extract(board: chess.Board, ply: int = 0) -> LightweightStateFeatures:
        turn = board.turn
        legal_moves = list(board.legal_moves)
        legal_count = len(legal_moves)

        # 1. Material
        w_p = len(board.pieces(chess.PAWN, chess.WHITE))
        b_p = len(board.pieces(chess.PAWN, chess.BLACK))
        w_n = len(board.pieces(chess.KNIGHT, chess.WHITE))
        b_n = len(board.pieces(chess.KNIGHT, chess.BLACK))
        w_b = len(board.pieces(chess.BISHOP, chess.WHITE))
        b_b = len(board.pieces(chess.BISHOP, chess.BLACK))
        w_r = len(board.pieces(chess.ROOK, chess.WHITE))
        b_r = len(board.pieces(chess.ROOK, chess.BLACK))
        w_q = len(board.pieces(chess.QUEEN, chess.WHITE))
        b_q = len(board.pieces(chess.QUEEN, chess.BLACK))

        w_pts = w_p * 1 + w_n * 3 + w_b * 3 + w_r * 5 + w_q * 9
        b_pts = b_p * 1 + b_n * 3 + b_b * 3 + b_r * 5 + b_q * 9
        mat_balance = w_pts - b_pts
        total_non_pawn = (w_n + b_n) * 3 + (w_b + b_b) * 3 + (w_r + b_r) * 5 + (w_q + b_q) * 9

        # Opposite colored bishops
        opposite_bishops = False
        if w_b == 1 and b_b == 1:
            w_sq = list(board.pieces(chess.BISHOP, chess.WHITE))[0]
            b_sq = list(board.pieces(chess.BISHOP, chess.BLACK))[0]
            # (rank + file) % 2 gives square color
            w_color = (chess.square_rank(w_sq) + chess.square_file(w_sq)) % 2
            b_color = (chess.square_rank(b_sq) + chess.square_file(b_sq)) % 2
            opposite_bishops = (w_color != b_color)

        # 2. Game Phase
        if ply < 18 and (w_pts + b_pts >= 60):
            phase = "opening"
        elif total_non_pawn <= 26 or (w_q == 0 and b_q == 0 and total_non_pawn <= 32):
            phase = "endgame"
        elif ply <= 34:
            phase = "early_middlegame"
        else:
            phase = "late_middlegame"

        # 3. Pawn Structure Analysis
        w_islands = _count_pawn_islands(board, chess.WHITE)
        b_islands = _count_pawn_islands(board, chess.BLACK)

        w_files = [0] * 8
        b_files = [0] * 8
        for sq in board.pieces(chess.PAWN, chess.WHITE):
            w_files[chess.square_file(sq)] += 1
        for sq in board.pieces(chess.PAWN, chess.BLACK):
            b_files[chess.square_file(sq)] += 1

        doubled = sum(max(0, count - 1) for count in w_files) + sum(max(0, count - 1) for count in b_files)

        isolated = 0
        for f in range(8):
            if w_files[f] > 0:
                left = w_files[f - 1] if f > 0 else 0
                right = w_files[f + 1] if f < 7 else 0
                if left == 0 and right == 0:
                    isolated += w_files[f]
            if b_files[f] > 0:
                left = b_files[f - 1] if f > 0 else 0
                right = b_files[f + 1] if f < 7 else 0
                if left == 0 and right == 0:
                    isolated += b_files[f]

        # Passed pawns
        passed_w = 0
        for sq in board.pieces(chess.PAWN, chess.WHITE):
            f = chess.square_file(sq)
            r = chess.square_rank(sq)
            # Check files f-1, f, f+1 ahead of r
            is_passed = True
            for check_f in [f - 1, f, f + 1]:
                if 0 <= check_f < 8:
                    for enemy_sq in board.pieces(chess.PAWN, chess.BLACK):
                        if chess.square_file(enemy_sq) == check_f and chess.square_rank(enemy_sq) > r:
                            is_passed = False
                            break
            if is_passed:
                passed_w += 1

        passed_b = 0
        for sq in board.pieces(chess.PAWN, chess.BLACK):
            f = chess.square_file(sq)
            r = chess.square_rank(sq)
            is_passed = True
            for check_f in [f - 1, f, f + 1]:
                if 0 <= check_f < 8:
                    for enemy_sq in board.pieces(chess.PAWN, chess.WHITE):
                        if chess.square_file(enemy_sq) == check_f and chess.square_rank(enemy_sq) < r:
                            is_passed = False
                            break
            if is_passed:
                passed_b += 1

        open_files = sum(1 for f in range(8) if w_files[f] == 0 and b_files[f] == 0)
        semi_open = sum(1 for f in range(8) if (w_files[f] == 0 and b_files[f] > 0) or (w_files[f] > 0 and b_files[f] == 0))

        # Central pawn tension
        tension = 0
        for sq in board.pieces(chess.PAWN, chess.WHITE):
            if sq in EXTENDED_CENTER:
                # White pawn attacks
                attacks = board.attacks(sq)
                for tgt in attacks:
                    if tgt in EXTENDED_CENTER and board.piece_at(tgt) == chess.Piece(chess.PAWN, chess.BLACK):
                        tension += 1

        pawn_arch = _classify_pawn_structure(board, w_p, b_p, open_files, tension)

        # 4. Tactical Density & King Safety
        captures_count = sum(1 for m in legal_moves if board.is_capture(m))
        checks_count = sum(1 for m in legal_moves if board.gives_check(m))
        tactical_score = captures_count * 2 + checks_count * 3

        # Hanging / undefended pieces
        hanging_w = 0
        for sq in chess.SQUARES:
            pc = board.piece_at(sq)
            if pc and pc.color == chess.WHITE and pc.piece_type != chess.KING:
                if board.is_attacked_by(chess.BLACK, sq) and not board.is_attacked_by(chess.WHITE, sq):
                    hanging_w += 1

        hanging_b = 0
        for sq in chess.SQUARES:
            pc = board.piece_at(sq)
            if pc and pc.color == chess.BLACK and pc.piece_type != chess.KING:
                if board.is_attacked_by(chess.WHITE, sq) and not board.is_attacked_by(chess.BLACK, sq):
                    hanging_b += 1

        tactical_score += (hanging_w + hanging_b) * 2

        # Center control
        center_w = sum(1 for sq in EXTENDED_CENTER if board.is_attacked_by(chess.WHITE, sq))
        center_b = sum(1 for sq in EXTENDED_CENTER if board.is_attacked_by(chess.BLACK, sq))

        # King exposure (open squares and missing pawn shelter in king shield)
        w_king_sq = board.king(chess.WHITE)
        b_king_sq = board.king(chess.BLACK)
        exp_w = 0
        if w_king_sq is not None:
            for n_sq in board.attacks(w_king_sq):
                if not board.piece_at(n_sq):
                    exp_w += 1
                if board.is_attacked_by(chess.BLACK, n_sq):
                    exp_w += 1

        exp_b = 0
        if b_king_sq is not None:
            for n_sq in board.attacks(b_king_sq):
                if not board.piece_at(n_sq):
                    exp_b += 1
                if board.is_attacked_by(chess.WHITE, n_sq):
                    exp_b += 1

        # Space advantage (controlled ranks 5-8 for White, 1-4 for Black)
        space_w = sum(1 for sq in range(32, 64) if board.is_attacked_by(chess.WHITE, sq))
        space_b = sum(1 for sq in range(0, 32) if board.is_attacked_by(chess.BLACK, sq))

        # Material asymmetry & unusual state score
        piece_asym = abs(w_q - b_q) * 9 + abs(w_r - b_r) * 5 + abs(w_b - b_b) * 3 + abs(w_n - b_n) * 3
        unusual_score = 0.0
        if abs(w_q - b_q) >= 1 and total_non_pawn >= 20:
            unusual_score += 1.5  # Queen imbalance in non-endgame
        if (passed_w > 0 or passed_b > 0) and phase in ("opening", "early_middlegame"):
            unusual_score += 1.0  # Premature passed pawns
        if w_king_sq is not None and chess.square_rank(w_king_sq) >= 3 and phase != "endgame":
            unusual_score += 1.5  # King wandering in middlegame
        if b_king_sq is not None and chess.square_rank(b_king_sq) <= 4 and phase != "endgame":
            unusual_score += 1.5
        if opposite_bishops and phase == "endgame":
            unusual_score += 0.8

        return LightweightStateFeatures(
            ply=ply,
            game_phase=phase,
            legal_moves_count=legal_count,
            is_check=board.is_check(),
            is_game_over=board.is_game_over(),
            material_balance=mat_balance,
            total_non_pawn_material=total_non_pawn,
            queens_count=w_q + b_q,
            rooks_count=w_r + b_r,
            bishops_count=w_b + b_b,
            knights_count=w_n + b_n,
            pawns_count=w_p + b_p,
            has_bishop_pair_white=(w_b >= 2),
            has_bishop_pair_black=(b_b >= 2),
            opposite_colored_bishops=opposite_bishops,
            pawn_islands_white=w_islands,
            pawn_islands_black=b_islands,
            isolated_pawns_total=isolated,
            doubled_pawns_total=doubled,
            passed_pawns_white=passed_w,
            passed_pawns_black=passed_b,
            central_pawn_tension=tension,
            open_files_count=open_files,
            semi_open_files_count=semi_open,
            pawn_structure_archetype=pawn_arch,
            tactical_tension_score=tactical_score,
            hanging_pieces_white=hanging_w,
            hanging_pieces_black=hanging_b,
            center_control_white=center_w,
            center_control_black=center_b,
            king_exposure_white=exp_w,
            king_exposure_black=exp_b,
            space_advantage_white=space_w - space_b,
            material_asymmetry=piece_asym,
            unusual_state_score=round(unusual_score, 2),
        )
