"""Universal chess board tensor encoding and move vocabulary mapping.

Provides deterministic, zero-allocation representations for:
1. 18-plane (18, 8, 8) board state tensor.
2. 4,544-element universal move policy vocabulary.
3. Legal move masking for guaranteed legal candidate selection.
"""

from typing import Dict, List, Optional, Tuple
import chess
import numpy as np
import torch

# Construct the universal move vocabulary:
# In chess, any move is defined by from_square (0..63) and to_square (0..63),
# with promotions to Queen, Rook, Bishop, Knight on 8th / 1st ranks.
_ALL_MOVES: List[str] = []
for from_sq in chess.SQUARES:
    for to_sq in chess.SQUARES:
        if from_sq != to_sq:
            # Standard move
            _ALL_MOVES.append(chess.Move(from_sq, to_sq).uci())
            from_rank = chess.square_rank(from_sq)
            to_rank = chess.square_rank(to_sq)
            if (from_rank == 6 and to_rank == 7) or (from_rank == 1 and to_rank == 0):
                for p in [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]:
                    _ALL_MOVES.append(chess.Move(from_sq, to_sq, promotion=p).uci())

_ALL_MOVES_SORTED: List[str] = sorted(list(set(_ALL_MOVES)))

MOVE_TO_INDEX: Dict[str, int] = {m: i for i, m in enumerate(_ALL_MOVES_SORTED)}
INDEX_TO_MOVE: List[str] = _ALL_MOVES_SORTED
NUM_MOVE_CLASSES: int = len(_ALL_MOVES_SORTED)  # Exactly 4544

# Precomputed piece plane indices: (piece_type, color) -> channel (0..11)
_PIECE_CHANNEL_MAP: Dict[Tuple[int, bool], int] = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

BOARD_CHANNELS: int = 18


def move_uci_to_index(uci: str) -> Optional[int]:
    """Map a UCI move string (e.g. 'e2e4', 'e7e8q') to vocabulary index."""
    return MOVE_TO_INDEX.get(uci)


def index_to_move_uci(idx: int) -> str:
    """Map a vocabulary index back to UCI string."""
    if 0 <= idx < NUM_MOVE_CLASSES:
        return INDEX_TO_MOVE[idx]
    raise IndexError(f"Move index {idx} out of range [0, {NUM_MOVE_CLASSES - 1}]")


def encode_board(board: chess.Board) -> torch.Tensor:
    """Encodes a python-chess Board into an (18, 8, 8) float32 tensor.

    Planes:
        0..5:   White pieces (P, N, B, R, Q, K)
        6..11:  Black pieces (p, n, b, r, q, k)
        12:     Active player turn (1.0 for White, 0.0 for Black)
        13:     White Kingside castling right
        14:     White Queenside castling right
        15:     Black Kingside castling right
        16:     Black Queenside castling right
        17:     En passant square marker (1.0 on square, 0.0 elsewhere)
    """
    planes = np.zeros((BOARD_CHANNELS, 8, 8), dtype=np.float32)

    # 1. Piece positions
    piece_map = board.piece_map()
    for sq, piece in piece_map.items():
        ch = _PIECE_CHANNEL_MAP.get((piece.piece_type, piece.color))
        if ch is not None:
            r = chess.square_rank(sq)
            f = chess.square_file(sq)
            planes[ch, r, f] = 1.0

    # 2. Side to move
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    # 3. Castling availability
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1.0

    # 4. En passant target
    if board.ep_square is not None:
        r = chess.square_rank(board.ep_square)
        f = chess.square_file(board.ep_square)
        planes[17, r, f] = 1.0

    return torch.from_numpy(planes)


def encode_fen(fen: str) -> torch.Tensor:
    """Helper to parse FEN string and encode to (18, 8, 8) tensor."""
    board = chess.Board(fen)
    return encode_board(board)


def get_legal_moves_mask(
    board: chess.Board,
    illegal_value: float = -1e9,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generates an additive logits mask for legal moves.

    Legal moves have 0.0; illegal moves have illegal_value (e.g. -1e9).
    Shape: (NUM_MOVE_CLASSES,)
    """
    mask = torch.full((NUM_MOVE_CLASSES,), illegal_value, dtype=torch.float32, device=device)
    for m in board.legal_moves:
        idx = MOVE_TO_INDEX.get(m.uci())
        if idx is not None:
            mask[idx] = 0.0
    return mask


def get_legal_moves_bool_mask(
    board: chess.Board,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Generates a boolean mask: True for legal moves, False otherwise."""
    mask = torch.zeros(NUM_MOVE_CLASSES, dtype=torch.bool, device=device)
    for m in board.legal_moves:
        idx = MOVE_TO_INDEX.get(m.uci())
        if idx is not None:
            mask[idx] = True
    return mask
