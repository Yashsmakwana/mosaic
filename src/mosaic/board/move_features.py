"""Objective board and move feature extraction.

Hypothesis-neutral extraction of standard geometric and game-theoretic board properties.
These are factual characteristics, kept strictly separate from engine evaluations
and qualitative LLM judgments.
"""

from typing import Any, Dict, Optional
import chess

# Standard piece values for material balance calculation
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}


def calculate_material_balance(board: chess.Board) -> int:
    """Calculates White material minus Black material in pawns."""
    white_mat = sum(len(board.pieces(piece_type, chess.WHITE)) * val for piece_type, val in PIECE_VALUES.items())
    black_mat = sum(len(board.pieces(piece_type, chess.BLACK)) * val for piece_type, val in PIECE_VALUES.items())
    return white_mat - black_mat


def extract_board_features(board: chess.Board) -> Dict[str, Any]:
    """Extracts objective, hypothesis-neutral features directly from a board state."""
    legal_moves = list(board.legal_moves)
    legal_move_count = len(legal_moves)

    # Number of squares attacked by each color
    white_attacks = 0
    black_attacks = 0
    for sq in chess.SQUARES:
        if board.is_attacked_by(chess.WHITE, sq):
            white_attacks += 1
        if board.is_attacked_by(chess.BLACK, sq):
            black_attacks += 1

    return {
        "turn": "white" if board.turn == chess.WHITE else "black",
        "halfmove_clock": board.halfmove_clock,
        "fullmove_number": board.fullmove_number,
        "legal_move_count": legal_move_count,
        "is_check": board.is_check(),
        "is_checkmate": board.is_checkmate(),
        "is_stalemate": board.is_stalemate(),
        "material_balance": calculate_material_balance(board),
        "white_attacked_squares": white_attacks,
        "black_attacked_squares": black_attacks,
        "has_queens": bool(board.pieces(chess.QUEEN, chess.WHITE) or board.pieces(chess.QUEEN, chess.BLACK)),
    }


def extract_move_features(board: chess.Board, move_uci: Any) -> Dict[str, Any]:
    """Extracts objective features of a specific move executed on the board."""
    if isinstance(move_uci, chess.Move):
        move = move_uci
    else:
        try:
            move = chess.Move.from_uci(str(move_uci))
        except ValueError:
            return {"valid_uci": False}

    if not board.is_legal(move):
        return {"valid_uci": True, "is_legal": False}

    piece = board.piece_at(move.from_square)
    piece_type_name = chess.piece_name(piece.piece_type) if piece else "unknown"

    is_capture = board.is_capture(move)
    is_castling = board.is_castling(move)
    is_promotion = move.promotion is not None

    # Test move on copy for check/checkmate
    board_copy = board.copy()
    board_copy.push(move)
    gives_check = board_copy.is_check()
    gives_checkmate = board_copy.is_checkmate()

    return {
        "valid_uci": True,
        "is_legal": True,
        "move_uci": move_uci,
        "piece_moved": piece_type_name,
        "is_capture": is_capture,
        "is_castling": is_castling,
        "is_promotion": is_promotion,
        "promotion_piece": chess.piece_name(move.promotion) if is_promotion else None,
        "gives_check": gives_check,
        "gives_checkmate": gives_checkmate,
    }
