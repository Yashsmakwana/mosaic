"""Multi-perspective analysis of individual chess moves."""

from typing import Any, Dict, Optional
import chess

from mosaic.analysis.position_analyzer import MultiEngineAnalysis, PositionAnalyzer
from mosaic.engines.base import EngineAnalysisResult


class MoveAnalyzer:
    """Evaluates candidate and played moves across the multi-engine spectrum."""

    def __init__(self, position_analyzer: PositionAnalyzer) -> None:
        self.position_analyzer = position_analyzer

    def analyze_move_perspectives(
        self,
        fen: str,
        move_uci: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Analyzes a move from the position using each specialist engine."""
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)

        # Baseline evaluation before move
        baseline = self.position_analyzer.analyze_independent(fen, context=context)

        # Push move and evaluate resulting position
        board.push(move)
        resulting_fen = board.fen()
        post_move = self.position_analyzer.analyze_independent(resulting_fen, context=context)

        perspectives = {}
        for eng_name, res in baseline.analyses.items():
            candidate = res.candidate_move
            is_engine_top_choice = (candidate == move_uci)
            post_res = post_move.analyses.get(eng_name)

            perspectives[eng_name] = {
                "is_candidate_choice": is_engine_top_choice,
                "engine_choice": candidate,
                "pre_move_eval": res.evaluation.model_dump(),
                "post_move_eval": post_res.evaluation.model_dump() if post_res else None,
            }

        return {
            "fen": fen,
            "move_uci": move_uci,
            "perspectives": perspectives,
        }
