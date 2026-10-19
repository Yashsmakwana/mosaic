"""Tests for specialist chess engines interface and normalization."""

import chess
import pytest

from mosaic.engines.base import EngineAnalysisResult
from mosaic.engines.lc0 import Lc0Engine
from mosaic.engines.maia import MaiaEngine
from mosaic.engines.otter import OtterEngine
from mosaic.engines.stockfish import StockfishEngine


@pytest.fixture
def starting_fen():
    return chess.STARTING_FEN


@pytest.fixture
def tactical_fen():
    # Famous Kasparov 24.Rxd4 position from Kasparov vs Topalov 1999
    return "r4rk1/pb2qp1p/1np3pB/N7/3pPQP1/7B/PP3P1P/1K1R4 b - - 0 24"


def test_stockfish_engine_normalized_output(starting_fen):
    engine = StockfishEngine()
    result = engine.analyze_position(starting_fen)

    assert isinstance(result, EngineAnalysisResult)
    assert result.engine == "stockfish"
    assert result.position_fen == starting_fen
    assert result.candidate_move is not None
    assert result.evaluation.type in ["cp", "mate"]
    assert len(result.top_moves) > 0
    assert result.raw_output is not None
    assert "engine_specific" in result.model_dump()


def test_lc0_engine_wdl_preservation(starting_fen):
    engine = Lc0Engine()
    result = engine.analyze_position(starting_fen)

    assert result.engine == "lc0"
    assert result.evaluation.type == "win_rate"
    assert result.evaluation.wdl is not None
    assert len(result.evaluation.wdl) == 3
    assert result.nodes is not None
    assert result.raw_output is not None


def test_maia_engine_human_probabilities(starting_fen):
    engine = MaiaEngine(config={"model": "maia-1500"})
    result = engine.analyze_position(starting_fen)

    assert result.engine == "maia"
    assert result.evaluation.type == "probability"
    assert result.top_moves[0].probability is not None
    assert "model_tier" in result.engine_specific
    assert result.engine_specific["model_tier"] == "maia-1500"


def test_otter_engine_history_and_clock_conditioning(tactical_fen):
    context = {
        "move_history": ["e2e4", "d7d6", "d2d4", "g8f6", "b1c3", "g7g6"],
        "white_clock": 45.0,  # Under 60s -> time trouble
        "black_clock": 35.0,
    }
    engine = OtterEngine()
    result = engine.analyze_position(tactical_fen, context=context)

    assert result.engine == "otter"
    assert result.engine_specific["time_trouble_mode"] is True
    assert result.engine_specific["history_length_used"] == 6
    assert result.raw_output is not None
