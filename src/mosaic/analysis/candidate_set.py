"""Unified Candidate Move Set Builder for MOSAIC Experiment 002.

Extracts, deduplicates, and evaluates candidate moves across Stockfish, Lc0, Maia, and Otter.
Guarantees anti-leakage: human_played is recorded as post-hoc ground truth but never used
in candidate scoring or selection.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import chess.engine
from mosaic.analysis.challenge import (
    CandidateChallengeFeatures,
    extract_challenge_features,
)
from mosaic.utils.config import load_config


@dataclass
class CandidateMoveRecord:
    """Unified representation of a candidate move with specialist provenance and challenge features."""

    position_id: str
    game_id: str
    fen: str
    side_to_move: str
    move: str
    source_specialists: List[str]
    specialist_agreement_count: int

    # Specialist Evaluations
    stockfish_rank: Optional[int]
    stockfish_eval: Optional[float]
    stockfish_cpl: float

    lc0_rank: Optional[int]
    lc0_score: Optional[float]

    maia_rank: Optional[int]
    maia_probability: Optional[float]

    otter_rank: Optional[int]
    otter_probability: Optional[float]

    # Ground truth (Anti-leakage: NEVER exposed to decision/ranking functions)
    human_played: bool

    # Challenge features
    challenge_features: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CandidateSetBuilder:
    """Builds unified, deduplicated candidate sets with exact CPL and challenge features."""

    def __init__(
        self,
        stockfish_binary_path: Optional[str] = None,
        evaluate_unranked_moves: bool = True,
        unranked_eval_depth: int = 12,
    ) -> None:
        self.evaluate_unranked_moves = evaluate_unranked_moves
        self.unranked_eval_depth = unranked_eval_depth

        if stockfish_binary_path is None:
            cfg = load_config("engines")
            stockfish_binary_path = cfg["analysis"]["stockfish"]["binary_path"]
        self.stockfish_binary_path = str(stockfish_binary_path)
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _ensure_stockfish(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(
                self.stockfish_binary_path
            )
        return self._engine

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __enter__(self) -> "CandidateSetBuilder":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def build_candidates_for_position(
        self, pos_annotated: Dict[str, Any]
    ) -> List[CandidateMoveRecord]:
        """Build candidate records for a single annotated position from Experiment 001."""
        fen = pos_annotated["fen"]
        pos_id = pos_annotated["position_id"]
        game_id = pos_annotated["game_id"]
        board = chess.Board(fen)
        side_to_move = "white" if board.turn == chess.WHITE else "black"
        actual_human_move = pos_annotated.get("played_move")

        engine_analyses = pos_annotated["engine_analyses"]
        sf_analysis = engine_analyses.get("stockfish", {})
        lc0_analysis = engine_analyses.get("lc0", {})
        maia_analysis = engine_analyses.get("maia", {})
        otter_analysis = engine_analyses.get("otter", {})

        # 1. Parse Stockfish Top Moves
        sf_moves_dict: Dict[str, Tuple[int, float]] = {}  # move -> (rank, eval_cp)
        sf_best_eval: float = 0.0
        if "top_moves" in sf_analysis:
            for idx, item in enumerate(sf_analysis["top_moves"], start=1):
                mv = item["move"]
                score_val = item.get("score", {}).get("value", 0.0)
                if idx == 1:
                    sf_best_eval = float(score_val)
                sf_moves_dict[mv] = (idx, float(score_val))

        # 2. Parse Lc0 Top Moves
        lc0_moves_dict: Dict[str, Tuple[int, float]] = {}
        if "top_moves" in lc0_analysis:
            for idx, item in enumerate(lc0_analysis["top_moves"], start=1):
                mv = item["move"]
                val = item.get("score", {}).get("value", 0.0)
                lc0_moves_dict[mv] = (idx, float(val))

        # 3. Parse Maia Top Moves
        maia_moves_dict: Dict[str, Tuple[int, float]] = {}
        if "top_moves" in maia_analysis:
            for idx, item in enumerate(maia_analysis["top_moves"], start=1):
                mv = item["move"]
                val = item.get("score", {}).get("value", 0.0)
                maia_moves_dict[mv] = (idx, float(val))

        # 4. Parse Otter Top Moves
        otter_moves_dict: Dict[str, Tuple[int, float]] = {}
        if "top_moves" in otter_analysis:
            for idx, item in enumerate(otter_analysis["top_moves"], start=1):
                mv = item["move"]
                val = item.get("score", {}).get("value", 0.0)
                otter_moves_dict[mv] = (idx, float(val))

        # 5. Union of all candidate moves
        all_candidate_moves = sorted(
            list(
                set(sf_moves_dict.keys())
                | set(lc0_moves_dict.keys())
                | set(maia_moves_dict.keys())
                | set(otter_moves_dict.keys())
            )
        )

        records: List[CandidateMoveRecord] = []

        for mv_uci in all_candidate_moves:
            try:
                move_obj = chess.Move.from_uci(mv_uci)
                if move_obj not in board.legal_moves:
                    continue
            except Exception:
                continue

            # Determine sources
            sources = []
            if mv_uci in sf_moves_dict:
                sources.append("stockfish")
            if mv_uci in lc0_moves_dict:
                sources.append("lc0")
            if mv_uci in maia_moves_dict:
                sources.append("maia")
            if mv_uci in otter_moves_dict:
                sources.append("otter")

            # Stockfish evaluation & CPL
            sf_rank: Optional[int] = None
            sf_eval: Optional[float] = None
            sf_cpl: float = 0.0

            if mv_uci in sf_moves_dict:
                sf_rank, sf_eval = sf_moves_dict[mv_uci]
                sf_cpl = max(0.0, sf_best_eval - sf_eval)
            elif self.evaluate_unranked_moves:
                # Evaluate unranked candidate move via persistent Stockfish
                eng = self._ensure_stockfish()
                try:
                    info = eng.analyse(
                        board,
                        chess.engine.Limit(depth=self.unranked_eval_depth),
                        root_moves=[move_obj],
                    )
                    score = info["score"]
                    pov_score = (
                        score.white()
                        if board.turn == chess.WHITE
                        else score.black()
                    )
                    eval_cp = float(pov_score.score(mate_score=10000))
                    sf_eval = eval_cp
                    sf_cpl = max(0.0, sf_best_eval - sf_eval)
                except Exception:
                    sf_eval = None
                    sf_cpl = 999.0
            else:
                sf_eval = None
                sf_cpl = 999.0

            # Lc0 data
            lc0_rank = lc0_moves_dict[mv_uci][0] if mv_uci in lc0_moves_dict else None
            lc0_score = lc0_moves_dict[mv_uci][1] if mv_uci in lc0_moves_dict else None

            # Maia data
            maia_rank = maia_moves_dict[mv_uci][0] if mv_uci in maia_moves_dict else None
            maia_prob = maia_moves_dict[mv_uci][1] if mv_uci in maia_moves_dict else None

            # Otter data
            otter_rank = otter_moves_dict[mv_uci][0] if mv_uci in otter_moves_dict else None
            otter_prob = otter_moves_dict[mv_uci][1] if mv_uci in otter_moves_dict else None

            # Anti-leakage human ground truth
            human_played = (mv_uci == actual_human_move)

            # Compute 14 challenge features and 7 challenge scores
            challenge_feats = extract_challenge_features(
                board=board,
                move=move_obj,
                stockfish_best_eval=sf_best_eval,
                candidate_eval=sf_eval,
                candidate_cpl=sf_cpl,
                source_specialists=sources,
                maia_prob=maia_prob,
                otter_prob=otter_prob,
            )

            rec = CandidateMoveRecord(
                position_id=pos_id,
                game_id=game_id,
                fen=fen,
                side_to_move=side_to_move,
                move=mv_uci,
                source_specialists=sources,
                specialist_agreement_count=len(sources),
                stockfish_rank=sf_rank,
                stockfish_eval=sf_eval,
                stockfish_cpl=round(sf_cpl, 2),
                lc0_rank=lc0_rank,
                lc0_score=lc0_score,
                maia_rank=maia_rank,
                maia_probability=maia_prob,
                otter_rank=otter_rank,
                otter_probability=otter_prob,
                human_played=human_played,
                challenge_features=challenge_feats.to_dict(),
            )
            records.append(rec)

        return records
