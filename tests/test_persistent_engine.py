"""Tests verifying persistent engine subprocess sessions for Stockfish and Lc0."""

import chess
import pytest

from mosaic.analysis.position_analyzer import PositionAnalyzer
from mosaic.engines.lc0 import Lc0Engine
from mosaic.engines.stockfish import StockfishEngine


def test_stockfish_persistent_engine_session():
    sf = StockfishEngine()
    if not sf.is_available():
        pytest.skip("Stockfish binary not available")

    fen1 = chess.STARTING_FEN
    fen2 = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"

    try:
        # First call spawns engine
        res1 = sf.analyze_position(fen1, depth=6, multipv=1)
        pid1 = sf.get_pid()
        assert pid1 is not None, "Stockfish subprocess PID should be active"

        # Second call must reuse the exact same running process
        res2 = sf.analyze_position(fen2, depth=6, multipv=1)
        pid2 = sf.get_pid()
        assert pid2 is not None

        assert pid1 == pid2, f"Stockfish process was recreated! PID changed from {pid1} to {pid2}"
    finally:
        sf.close()
        assert sf.get_pid() is None, "Stockfish process should be closed"


def test_lc0_persistent_engine_session():
    lc0 = Lc0Engine(config={"nodes": 10, "backend": "cuda-fp16", "timeout_seconds": 15.0})
    if not lc0.is_available():
        pytest.skip("Lc0 binary/weights not available")

    fen1 = chess.STARTING_FEN
    fen2 = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"

    try:
        # First call spawns engine and loads network
        res1 = lc0.analyze_position(fen1, nodes=10, multipv=1)
        pid1 = lc0.get_pid()
        assert pid1 is not None, "Lc0 subprocess PID should be active"

        # Second call must reuse the exact same running process without reloading weights
        res2 = lc0.analyze_position(fen2, nodes=10, multipv=1)
        pid2 = lc0.get_pid()
        assert pid2 is not None

        assert pid1 == pid2, f"Lc0 process was recreated! PID changed from {pid1} to {pid2}"
    finally:
        lc0.close()
        assert lc0.get_pid() is None, "Lc0 process should be closed"


def test_position_analyzer_lifecycle_and_context_manager():
    with PositionAnalyzer() as analyzer:
        assert len(analyzer.engines) == len(analyzer.specialist_names)
        assert "stockfish" in analyzer.engines
        assert "lc0" in analyzer.engines

    # Once exited, persistent engines should be closed
    assert analyzer.engines["stockfish"].get_pid() is None
    assert analyzer.engines["lc0"].get_pid() is None
