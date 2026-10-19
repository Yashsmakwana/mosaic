"""Unit tests for universal chess board encoding and move vocabulary."""

import chess
import pytest
import torch

from mosaic.neural.encoding import (
    BOARD_CHANNELS,
    INDEX_TO_MOVE,
    MOVE_TO_INDEX,
    NUM_MOVE_CLASSES,
    encode_board,
    encode_fen,
    get_legal_moves_bool_mask,
    get_legal_moves_mask,
    index_to_move_uci,
    move_uci_to_index,
)


def test_universal_move_vocabulary():
    """Verify universal move vocabulary size and 1-to-1 roundtrip integrity."""
    assert NUM_MOVE_CLASSES == 4544
    assert len(INDEX_TO_MOVE) == 4544
    assert len(MOVE_TO_INDEX) == 4544

    # Test roundtrips for standard moves and promotions
    test_moves = ["e2e4", "d7d5", "g1f3", "e7e8q", "a2a1n", "h7h8r"]
    for m in test_moves:
        idx = move_uci_to_index(m)
        assert idx is not None
        assert 0 <= idx < NUM_MOVE_CLASSES
        recovered = index_to_move_uci(idx)
        assert recovered == m


def test_board_tensor_encoding():
    """Verify board tensor dimensions, channels, and turn semantics."""
    board = chess.Board()
    tensor = encode_board(board)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (BOARD_CHANNELS, 8, 8)
    assert tensor.dtype == torch.float32

    # White pawns on rank 2 (index 1 in 0-indexed ranks)
    assert tensor[0, 1, :].sum().item() == 8.0  # 8 white pawns
    # Black pawns on rank 7 (index 6)
    assert tensor[6, 6, :].sum().item() == 8.0  # 8 black pawns
    # Turn: White to move -> channel 12 all 1s
    assert tensor[12, :, :].mean().item() == 1.0

    # Test after a move
    board.push_san("e4")
    tensor_black = encode_board(board)
    # Turn: Black to move -> channel 12 all 0s
    assert tensor_black[12, :, :].mean().item() == 0.0


def test_legal_moves_masking():
    """Verify legal move masking assigns 0.0 to legal moves and -1e9 to illegal moves."""
    board = chess.Board()
    mask = get_legal_moves_mask(board, illegal_value=-1e9)

    assert mask.shape == (NUM_MOVE_CLASSES,)
    legal_count = len(list(board.legal_moves))
    assert legal_count == 20  # Standard starting position has 20 legal moves

    # Count entries equal to 0.0
    zero_count = (mask == 0.0).sum().item()
    assert zero_count == legal_count

    # Count entries equal to -1e9
    neg_count = (mask == -1e9).sum().item()
    assert neg_count == NUM_MOVE_CLASSES - legal_count

    # Boolean mask check
    bool_mask = get_legal_moves_bool_mask(board)
    assert bool_mask.sum().item() == 20
