"""MOSAIC Neural Model Distillation Package (Experiment 011)."""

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

__all__ = [
    "BOARD_CHANNELS",
    "NUM_MOVE_CLASSES",
    "MOVE_TO_INDEX",
    "INDEX_TO_MOVE",
    "encode_board",
    "encode_fen",
    "get_legal_moves_mask",
    "get_legal_moves_bool_mask",
    "move_uci_to_index",
    "index_to_move_uci",
]
