"""Neural leaf state evaluation and batching for standalone chess search.

Provides:
1. Batched board tensor encoding.
2. Fast forward-pass evaluation for value, policy priors, and challenge proxy.
3. Strict terminal state handling (checkmate = -1.0, draw = 0.0).
4. In-memory transposition/evaluation caching.
5. Zero runtime engine dependency.
"""

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import chess
import numpy as np
import torch
import torch.nn.functional as F

from mosaic.neural.encoding import (
    BOARD_CHANNELS,
    INDEX_TO_MOVE,
    NUM_MOVE_CLASSES,
    _PIECE_CHANNEL_MAP,
    encode_board,
    get_legal_moves_mask,
    index_to_move_uci,
    move_uci_to_index,
)
from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.utils.logging import get_logger

logger = get_logger("search.evaluator_leaf")


def encode_boards_batch(boards: List[chess.Board]) -> torch.Tensor:
    """Encodes a batch of python-chess Boards into a (B, 18, 8, 8) float32 tensor."""
    batch_size = len(boards)
    if batch_size == 0:
        return torch.empty((0, BOARD_CHANNELS, 8, 8), dtype=torch.float32)

    planes = np.zeros((batch_size, BOARD_CHANNELS, 8, 8), dtype=np.float32)

    for i, board in enumerate(boards):
        piece_map = board.piece_map()
        for sq, piece in piece_map.items():
            ch = _PIECE_CHANNEL_MAP.get((piece.piece_type, piece.color))
            if ch is not None:
                r = chess.square_rank(sq)
                f = chess.square_file(sq)
                planes[i, ch, r, f] = 1.0

        if board.turn == chess.WHITE:
            planes[i, 12, :, :] = 1.0

        if board.has_kingside_castling_rights(chess.WHITE):
            planes[i, 13, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            planes[i, 14, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            planes[i, 15, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            planes[i, 16, :, :] = 1.0

        if board.ep_square is not None:
            r = chess.square_rank(board.ep_square)
            f = chess.square_file(board.ep_square)
            planes[i, 17, r, f] = 1.0

    return torch.from_numpy(planes)


@dataclass
class LeafEvaluation:
    """Evaluation result for a single board position."""

    fen: str
    is_terminal: bool
    value: float  # Perspective of side to move in this state [-1.0, 1.0]
    challenge: float  # Strategic challenge / tension proxy [0.0, 1.0]
    legal_moves: List[chess.Move] = field(default_factory=list)
    move_probs: Dict[str, float] = field(default_factory=dict)
    top_moves: List[Tuple[chess.Move, float]] = field(default_factory=list)
    raw_logits: Optional[torch.Tensor] = None


class BatchedNeuralLeafEvaluator:
    """Evaluates chess board positions using a trained MOSAIC neural model."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
        cache_size: int = 100000,
    ):
        if device is None:
            device = torch.device("cpu")
        self.device = device
        self.model = model.to(self.device)
        self.model.eval()

        self.cache_size = cache_size
        self._cache: Dict[str, LeafEvaluation] = {}
        self.total_evaluations = 0
        self.cache_hits = 0
        self.forward_passes = 0

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        model_class: type = SoftMoEMosaicModel,
        device: Optional[torch.device] = None,
        **model_kwargs: Any,
    ) -> "BatchedNeuralLeafEvaluator":
        """Instantiates evaluator directly from saved model checkpoint."""
        if device is None:
            device = torch.device("cpu")

        model = model_class(**model_kwargs)
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state_dict)
        return cls(model=model, device=device)

    def clear_cache(self) -> None:
        """Clears the evaluation cache."""
        self._cache.clear()
        self.total_evaluations = 0
        self.cache_hits = 0
        self.forward_passes = 0

    def evaluate(self, board: chess.Board, top_k: int = 10) -> LeafEvaluation:
        """Evaluates a single board position with caching."""
        fen = board.fen()
        if fen in self._cache:
            self.cache_hits += 1
            return self._cache[fen]

        self.total_evaluations += 1

        # 1. Handle terminal conditions analytically
        if board.is_checkmate():
            eval_res = LeafEvaluation(
                fen=fen,
                is_terminal=True,
                value=-1.0,  # Side to move has been checkmated
                challenge=1.0,
                legal_moves=[],
                move_probs={},
                top_moves=[],
            )
            self._cache[fen] = eval_res
            return eval_res

        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            eval_res = LeafEvaluation(
                fen=fen,
                is_terminal=True,
                value=0.0,  # Draw
                challenge=0.5,
                legal_moves=[],
                move_probs={},
                top_moves=[],
            )
            self._cache[fen] = eval_res
            return eval_res

        # 2. Forward pass through neural model
        b_tensor = encode_board(board).unsqueeze(0).to(self.device)
        self.forward_passes += 1

        with torch.no_grad():
            out = self.model(b_tensor)
            raw_logits = out["policy_logits"].squeeze(0)
            val_pred = float(out["value"].item())
            chal_pred = float(out["challenge"].item())

        # 3. Apply legal move masking
        legal_mask = get_legal_moves_mask(board, illegal_value=-1e9, device=self.device)
        masked_logits = raw_logits + legal_mask
        legal_probs = F.softmax(masked_logits, dim=-1)

        legal_moves = list(board.legal_moves)
        k_val = len(legal_moves)
        top_k_indices = torch.topk(legal_probs, k_val).indices

        move_probs: Dict[str, float] = {}
        top_moves: List[Tuple[chess.Move, float]] = []

        for idx in top_k_indices:
            idx_int = int(idx.item())
            m_uci = index_to_move_uci(idx_int)
            p_val = float(legal_probs[idx_int].item())
            m_obj = chess.Move.from_uci(m_uci)
            move_probs[m_uci] = round(p_val, 4)
            top_moves.append((m_obj, p_val))

        # Populate all legal move probabilities
        for m in legal_moves:
            m_uci = m.uci()
            if m_uci not in move_probs:
                idx = move_uci_to_index(m_uci)
                if idx is not None:
                    move_probs[m_uci] = round(float(legal_probs[idx].item()), 4)

        eval_res = LeafEvaluation(
            fen=fen,
            is_terminal=False,
            value=val_pred,
            challenge=chal_pred,
            legal_moves=legal_moves,
            move_probs=move_probs,
            top_moves=top_moves,
            raw_logits=masked_logits,
        )

        if len(self._cache) < self.cache_size:
            self._cache[fen] = eval_res

        return eval_res

    def evaluate_batch(
        self,
        boards: List[chess.Board],
        top_k: int = 10,
    ) -> List[LeafEvaluation]:
        """Evaluates a batch of positions efficiently with vectorized neural encoding."""
        if not boards:
            return []

        results: List[Optional[LeafEvaluation]] = [None] * len(boards)
        uncached_indices: List[int] = []
        uncached_boards: List[chess.Board] = []

        # 1. Check cache and handle terminals
        for i, b in enumerate(boards):
            fen = b.fen()
            if fen in self._cache:
                self.cache_hits += 1
                results[i] = self._cache[fen]
            elif b.is_checkmate():
                res = LeafEvaluation(
                    fen=fen,
                    is_terminal=True,
                    value=-1.0,
                    challenge=1.0,
                    legal_moves=[],
                    move_probs={},
                    top_moves=[],
                )
                self._cache[fen] = res
                results[i] = res
            elif (
                b.is_stalemate()
                or b.is_insufficient_material()
                or b.can_claim_threefold_repetition()
                or b.can_claim_fifty_moves()
            ):
                res = LeafEvaluation(
                    fen=fen,
                    is_terminal=True,
                    value=0.0,
                    challenge=0.5,
                    legal_moves=[],
                    move_probs={},
                    top_moves=[],
                )
                self._cache[fen] = res
                results[i] = res
            else:
                uncached_indices.append(i)
                uncached_boards.append(b)

        if not uncached_boards:
            return [r for r in results if r is not None]

        self.total_evaluations += len(uncached_boards)
        self.forward_passes += 1

        # 2. Vectorized forward pass
        batch_tensor = encode_boards_batch(uncached_boards).to(self.device)
        with torch.no_grad():
            out = self.model(batch_tensor)
            policy_logits = out["policy_logits"]  # (B, 4544)
            values = out["value"]  # (B,)
            challenges = out["challenge"]  # (B,)

        # 3. Post-process each board in the batch
        for j, orig_idx in enumerate(uncached_indices):
            b = uncached_boards[j]
            fen = b.fen()
            raw_logits = policy_logits[j]
            val_pred = float(values[j].item())
            chal_pred = float(challenges[j].item())

            legal_mask = get_legal_moves_mask(b, illegal_value=-1e9, device=self.device)
            masked_logits = raw_logits + legal_mask
            legal_probs = F.softmax(masked_logits, dim=-1)

            legal_moves = list(b.legal_moves)
            k_val = len(legal_moves)
            top_k_indices = torch.topk(legal_probs, k_val).indices

            move_probs: Dict[str, float] = {}
            top_moves: List[Tuple[chess.Move, float]] = []

            for idx in top_k_indices:
                idx_int = int(idx.item())
                m_uci = index_to_move_uci(idx_int)
                p_val = float(legal_probs[idx_int].item())
                m_obj = chess.Move.from_uci(m_uci)
                move_probs[m_uci] = round(p_val, 4)
                top_moves.append((m_obj, p_val))

            for m in legal_moves:
                m_uci = m.uci()
                if m_uci not in move_probs:
                    idx = move_uci_to_index(m_uci)
                    if idx is not None:
                        move_probs[m_uci] = round(float(legal_probs[idx].item()), 4)

            eval_res = LeafEvaluation(
                fen=fen,
                is_terminal=False,
                value=val_pred,
                challenge=chal_pred,
                legal_moves=legal_moves,
                move_probs=move_probs,
                top_moves=top_moves,
                raw_logits=masked_logits,
            )

            if len(self._cache) < self.cache_size:
                self._cache[fen] = eval_res

            results[orig_idx] = eval_res

        return [r for r in results if r is not None]
