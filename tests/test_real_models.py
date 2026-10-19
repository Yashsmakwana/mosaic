"""Integration tests specifically verifying real, local models in runtime and Assets/."""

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
def italian_fen():
    return "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def test_real_stockfish_live(starting_fen):
    sf = StockfishEngine()
    assert sf.is_available(), "Stockfish binary must be present in runtime/engines/stockfish"
    res = sf.analyze_position(starting_fen, depth=10, multipv=3)

    assert isinstance(res, EngineAnalysisResult)
    assert res.engine == "stockfish"
    assert "Stockfish" in res.engine_version
    assert res.candidate_move in ["e2e4", "d2d4", "g1f3", "c2c4"]
    assert res.evaluation.type in ["cp", "mate"]
    assert len(res.top_moves) == 3
    assert res.nodes is not None and res.nodes > 0
    assert "nps" in res.engine_specific
    assert res.engine_specific["nps"] > 0


import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available for Lc0 on host")
def test_real_lc0_cuda_live(starting_fen):
    lc0 = Lc0Engine(config={"nodes": 50, "backend": "cuda-fp16", "timeout_seconds": 30.0})
    assert lc0.is_available(), "Lc0 binary and BT4 network must be present"
    res = lc0.analyze_position(starting_fen, nodes=50, multipv=3)

    assert isinstance(res, EngineAnalysisResult)
    assert res.engine == "lc0"
    assert "Lc0" in res.engine_version
    assert res.candidate_move is not None
    assert res.evaluation.type == "win_rate"
    assert res.evaluation.wdl is not None
    assert len(res.evaluation.wdl) == 3
    wdl_sum = sum(res.evaluation.wdl)
    assert 0.98 <= wdl_sum <= 1.02
    assert res.engine_specific["backend"] == "cuda-fp16"
    assert "BT4" in res.engine_specific["weights_file"]


def test_real_maia3_live(starting_fen):
    maia = MaiaEngine(config={"model": "maia3-79m", "device": "cpu", "multipv": 5})
    assert maia.is_available(), "Maia-3 79M checkpoint must be present in Assets/"
    res = maia.analyze_position(starting_fen, multipv=5)

    assert isinstance(res, EngineAnalysisResult)
    assert res.engine == "maia"
    assert res.engine_version == "maia3-79m"
    assert res.candidate_move in ["e2e4", "d2d4"]
    assert res.evaluation.type == "probability"
    assert len(res.top_moves) == 5
    assert "move_probabilities" in res.engine_specific
    assert "e2e4" in res.engine_specific["move_probabilities"]
    assert res.engine_specific["move_probabilities"]["e2e4"] > 0.5


def test_real_otter_live(italian_fen):
    otter = OtterEngine(config={"model": "otter-15.3m", "device": "cpu", "multipv": 5})
    assert otter.is_available(), "Otter step_995000 checkpoint must be present in Assets/"
    context = {
        "move_history": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"],
        "white_clock": 500.0,
        "black_clock": 520.0,
        "time_control": "600+0",
    }
    res = otter.analyze_position(italian_fen, context=context, multipv=5)

    assert isinstance(res, EngineAnalysisResult)
    assert res.engine == "otter"
    assert "step995000" in res.engine_version
    assert res.candidate_move is not None
    assert res.evaluation.type == "win_rate"
    assert 0.0 <= res.evaluation.value <= 1.0
    assert "aux_predictions" in res.engine_specific
    aux = res.engine_specific["aux_predictions"]
    assert "predicted_moving_piece" in aux
    assert "predicted_from_square" in aux
    assert "predicted_to_square" in aux
    assert res.engine_specific["history_length_used"] == 6
