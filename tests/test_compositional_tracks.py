"""Unit tests for Experiment 012 tracks and counterfactual pair verification."""

import chess
from pathlib import Path
import pytest

from mosaic.compositional.tracks import (
    CounterfactualPairRecord,
    TrackPosition,
    build_track_d_counterfactual,
)


def test_track_position_schema():
    pos = TrackPosition(
        position_id="test_001",
        track_id="track_a",
        fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        turn="black",
        source_type="human_standard",
        candidate_cpls={"c7c5": 0.0, "e7e5": 10.0},
        sound_moves=["c7c5", "e7e5"],
    )
    d = pos.to_dict()
    assert d["position_id"] == "test_001"
    assert d["track_id"] == "track_a"
    assert "c7c5" in d["candidate_cpls"]
    assert len(d["sound_moves"]) == 2


def test_track_d_counterfactual_schema(tmp_path):
    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    if not sf_path.exists():
        pytest.skip("Stockfish binary not found for test")

    import chess.engine
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    try:
        positions, pairs = build_track_d_counterfactual(engine, num_pairs=3)
        assert len(positions) == 6
        assert len(pairs) == 3

        for p in positions:
            b = chess.Board(p.fen)
            assert b.is_valid()
            assert not b.is_game_over()
            assert len(p.sound_moves) > 0

        for pair in pairs:
            assert pair.base_best_move is not None
            assert pair.counter_best_move is not None
    finally:
        engine.quit()
