"""MOSAIC v1.0.0 Standalone Production Engine API.

Usage:
    import sys
    sys.path.insert(0, 'releases/mosaic-v1.0.0/src')
    from mosaic_v1_engine import MosaicEngine
    import chess

    engine = MosaicEngine.load_default()
    board = chess.Board()
    result = engine.select_move(board)
    print(f"Selected move: {result['move_uci']} ({result['san']}) in {result['latency_ms']:.1f}ms")
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)


class MosaicEngine:
    """High-level standalone interface for MOSAIC v1.0.0."""

    def __init__(
        self,
        model_path: Path,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cpu")
        self.config = config
        self.model_path = model_path

        # Instantiate neural evaluator
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            model_path, SoftMoEMosaicModel, device=self.device
        )

        # Instantiate modular selectors
        sel_cfg = config["selector_configuration"]
        self.s1 = StaticHeuristicRanker(**sel_cfg["S1_StaticHeuristic"])
        self.s2 = ImprovedLearnedRanker(
            evaluator=self.evaluator, **sel_cfg["S2_ImprovedLearned"]
        )
        self.s3 = ConfidenceAwareRanker(
            learned_ranker=self.s2,
            heuristic_ranker=self.s1,
            **sel_cfg["S3_ConfidenceAware"],
        )

        # Candidate generator (G1 Tactical Forcing with K=5)
        k_val = config.get("candidate_generator", {}).get("max_candidates_k", 5)
        self.generator = CandidateGenerator(
            mode=GeneratorMode.G1,
            candidate_budget=k_val,
        )

    @classmethod
    def load_default(cls, base_dir: Optional[Path] = None) -> "MosaicEngine":
        """Loads engine from standard release layout."""
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent

        cfg_file = base_dir / "config" / "mosaic_v1_config.json"
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model_file = base_dir / cfg["model_file"]
        return cls(model_path=model_file, config=cfg)

    def select_move(
        self,
        board: chess.Board,
        candidate_moves: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Selects the best move for current board position.

        Args:
            board: chess.Board instance
            candidate_moves: Optional pre-filtered UCI move strings. If None,
                CandidateGenerator dynamically proposes top-K moves using G1 forcing expansion.

        Returns:
            Dictionary containing selected_move, san, latency_ms, scores.
        """
        if board.is_game_over():
            return {
                "move_uci": None,
                "san": None,
                "is_game_over": True,
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()

        # 1. Candidate Generation
        if candidate_moves is None:
            root_eval = self.evaluator.evaluate(board)
            policy_top_moves: List[Tuple[chess.Move, float]] = []
            for m in board.legal_moves:
                p = root_eval.move_probs.get(m.uci(), 0.0)
                policy_top_moves.append((m, p))
            policy_top_moves.sort(key=lambda x: x[1], reverse=True)

            cands = self.generator.generate(
                board, policy_top_moves=policy_top_moves[:3]
            )
            cand_ucis = [m.uci() for m in cands]
        else:
            cand_ucis = candidate_moves

        if not cand_ucis:
            legal = list(board.legal_moves)
            best_uci = legal[0].uci() if legal else None
            return {
                "move_uci": best_uci,
                "san": board.san(chess.Move.from_uci(best_uci)) if best_uci else None,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2. Confidence-Aware Selection
        res = self.s3.select(board, cand_ucis)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "move_uci": res.selected_move_uci,
            "san": res.selected_move_san,
            "latency_ms": round(lat_ms, 2),
            "score": res.selected_score,
            "uncertainty": res.uncertainty_score,
            "candidates_evaluated": cand_ucis,
            "candidate_scores": res.candidate_scores,
        }
