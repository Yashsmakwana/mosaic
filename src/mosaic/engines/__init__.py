"""Specialist chess engine adapters for MOSAIC."""

from mosaic.engines.base import ChessEngine, EngineAnalysisResult, EngineEvaluation, TopMoveInfo
from mosaic.engines.stockfish import StockfishEngine
from mosaic.engines.lc0 import Lc0Engine
from mosaic.engines.maia import MaiaEngine
from mosaic.engines.otter import OtterEngine
from mosaic.engines.dragon import DragonEngine

__all__ = [
    "ChessEngine",
    "EngineAnalysisResult",
    "EngineEvaluation",
    "TopMoveInfo",
    "StockfishEngine",
    "Lc0Engine",
    "MaiaEngine",
    "OtterEngine",
    "DragonEngine",
]
