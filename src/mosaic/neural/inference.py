"""Standalone neural chess inference entrypoint for MOSAIC.

Zero-Dependency Invariants:
1. Strictly NO external chess engines (Stockfish, Lc0, Maia, Otter, Dragon).
2. Strictly NO cached specialist files or databases.
3. Strictly NO network services.
4. Returns strictly legal moves via legal-move masking.
5. Operates purely in-memory on CPU (or optional GPU).
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import chess
import numpy as np
import torch
import torch.nn.functional as F

from mosaic.neural.encoding import (
    INDEX_TO_MOVE,
    NUM_MOVE_CLASSES,
    encode_board,
    get_legal_moves_mask,
    index_to_move_uci,
)
from mosaic.utils.logging import get_logger

logger = get_logger("neural.inference")


class StandaloneMOSAICInference:
    """Standalone inference engine for trained MOSAIC neural models."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
    ):
        if device is None:
            device = torch.device("cpu")  # Default to CPU for standalone edge benchmarking

        self.device = device
        self.model = model.to(self.device)
        self.model.eval()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        model_class: type,
        device: Optional[torch.device] = None,
        **model_kwargs: Any,
    ) -> "StandaloneMOSAICInference":
        """Instantiates standalone inference directly from a saved .pt checkpoint."""
        if device is None:
            device = torch.device("cpu")

        model = model_class(**model_kwargs)
        ckpt = torch.load(checkpoint_path, map_location=device)
        state_dict = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(state_dict)
        return cls(model=model, device=device)

    @torch.no_grad()
    def select_move(
        self,
        board_or_fen: Union[chess.Board, str],
        temperature: float = 0.0,
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Predicts the optimal legal move for a chess board state.

        Args:
            board_or_fen: python-chess Board or FEN string.
            temperature: 0.0 for deterministic greedy argmax, > 0.0 for sampling.
            top_k: Number of top candidate moves to return in distribution.

        Returns:
            Dictionary containing selected move, probabilities, value, challenge, and latency.
        """
        t0 = time.perf_counter()

        # Parse position
        if isinstance(board_or_fen, str):
            board = chess.Board(board_or_fen)
        else:
            board = board_or_fen

        if board.is_game_over():
            return {
                "selected_move_uci": None,
                "selected_move_san": None,
                "is_game_over": True,
                "inference_latency_ms": 0.0,
            }

        # 1. Encode position to (1, 18, 8, 8) tensor
        board_tensor = encode_board(board).unsqueeze(0).to(self.device)

        # 2. Forward pass through neural model
        output = self.model(board_tensor)
        raw_logits = output["policy_logits"].squeeze(0)  # (4544,)
        value_pred = float(output["value"].item())
        challenge_pred = float(output["challenge"].item())

        # 3. Apply legal-move masking (strictly eliminates illegal moves)
        legal_mask = get_legal_moves_mask(board, illegal_value=-1e9, device=self.device)
        masked_logits = raw_logits + legal_mask

        # 4. Compute probability distribution over legal moves
        legal_probs = F.softmax(masked_logits, dim=-1)

        # 5. Move selection
        if temperature <= 1e-4:
            selected_idx = int(torch.argmax(masked_logits).item())
        else:
            scaled_logits = masked_logits / temperature
            probs = F.softmax(scaled_logits, dim=-1)
            selected_idx = int(torch.multinomial(probs, num_samples=1).item())

        selected_uci = index_to_move_uci(selected_idx)
        selected_move = chess.Move.from_uci(selected_uci)

        # Verification of strict legal move validity
        assert selected_move in board.legal_moves, (
            f"CRITICAL SANITY FAILURE: Model selected illegal move '{selected_uci}'!"
        )

        selected_san = board.san(selected_move)

        # 6. Extract top-k legal candidates with probabilities
        top_k_indices = torch.topk(legal_probs, min(top_k, len(list(board.legal_moves)))).indices
        top_candidates: List[Dict[str, Any]] = []
        for idx in top_k_indices:
            idx_int = int(idx.item())
            m_uci = index_to_move_uci(idx_int)
            p_val = float(legal_probs[idx_int].item())
            m_san = board.san(chess.Move.from_uci(m_uci))
            top_candidates.append({"move_uci": m_uci, "move_san": m_san, "probability": round(p_val, 4)})

        # 7. Collect routing information if model is MoE
        routing_info: Dict[str, Any] = {}
        if "router_probs" in output:
            probs = output["router_probs"].squeeze(0).cpu().numpy().tolist()
            routing_info["router_probs"] = [round(p, 4) for p in probs]
            if "topk_indices" in output:
                topk_idx = output["topk_indices"].squeeze(0).cpu().numpy().tolist()
                routing_info["active_experts"] = topk_idx
            if "routing_entropy" in output:
                routing_info["routing_entropy"] = round(float(output["routing_entropy"].item()), 4)
        else:
            routing_info["architecture"] = "dense"

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "selected_move_uci": selected_uci,
            "selected_move_san": selected_san,
            "selected_move_prob": round(float(legal_probs[selected_idx].item()), 4),
            "top_candidates": top_candidates,
            "value_estimate": round(value_pred, 4),
            "challenge_estimate": round(challenge_pred, 4),
            "routing_info": routing_info,
            "inference_latency_ms": round(latency_ms, 3),
        }

    def benchmark_latency(
        self,
        test_fens: List[str],
        num_warmup: int = 5,
    ) -> Dict[str, float]:
        """Profiles pure CPU / GPU inference latency over multiple board states."""
        # Warmup
        for fen in test_fens[:num_warmup]:
            self.select_move(fen)

        latencies: List[float] = []
        for fen in test_fens:
            t0 = time.perf_counter()
            self.select_move(fen)
            latencies.append((time.perf_counter() - t0) * 1000.0)

        lat_arr = np.array(latencies)
        return {
            "mean_latency_ms": round(float(np.mean(lat_arr)), 3),
            "p50_latency_ms": round(float(np.median(lat_arr)), 3),
            "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 3),
            "p99_latency_ms": round(float(np.percentile(lat_arr, 99)), 3),
        }
