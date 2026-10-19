"""Tests for multi-engine analysis, 4! permutations, and disagreement metrics."""

import chess
import pytest

from mosaic.analysis.disagreement import calculate_disagreement
from mosaic.analysis.position_analyzer import PositionAnalyzer


@pytest.fixture
def test_fen():
    return "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def test_independent_multi_engine_analysis(test_fen):
    analyzer = PositionAnalyzer()
    res = analyzer.analyze_independent(test_fen)

    assert res.position == test_fen
    assert "stockfish" in res.analyses
    assert "lc0" in res.analyses
    assert "maia" in res.analyses
    assert "otter" in res.analyses

    # Verify each analysis is distinct and not merged prematurely
    for eng_name, eng_res in res.analyses.items():
        assert eng_res.engine == eng_name
        assert eng_res.raw_output is not None


def test_permutations_generation():
    analyzer = PositionAnalyzer()
    perms = analyzer.get_all_permutations()

    import math
    expected = math.factorial(len(analyzer.specialist_names))
    assert len(perms) == expected
    # All permutations must be unique
    unique_perms = {tuple(p) for p in perms}
    assert len(unique_perms) == expected
    # Each permutation must contain all specialists exactly once
    for p in perms:
        assert set(p) == set(analyzer.specialist_names)


def test_sequential_permutation_execution(test_fen):
    analyzer = PositionAnalyzer()
    perm = ["stockfish", "lc0", "maia", "otter"]

    seq_res = analyzer.analyze_sequential(test_fen, permutation=perm)

    assert seq_res.mode == "sequential"
    assert seq_res.permutation == perm
    assert len(seq_res.sequential_chain) == 4

    # Verify each step receives previous models in the chain
    chain = seq_res.sequential_chain
    assert chain[0].engine == "stockfish"
    assert chain[0].input_summary["prior_models_in_chain"] == []

    assert chain[1].engine == "lc0"
    assert chain[1].input_summary["prior_models_in_chain"] == ["stockfish"]

    assert chain[2].engine == "maia"
    assert chain[2].input_summary["prior_models_in_chain"] == ["stockfish", "lc0"]

    assert chain[3].engine == "otter"
    assert chain[3].input_summary["prior_models_in_chain"] == ["stockfish", "lc0", "maia"]


def test_disagreement_calculation():
    mock_analyses = {
        "stockfish": {
            "candidate_move": "e2e4",
            "top_moves": [{"move": "e2e4"}, {"move": "d2d4"}],
        },
        "lc0": {
            "candidate_move": "d2d4",
            "top_moves": [{"move": "d2d4"}, {"move": "c2c4"}],
        },
        "maia": {
            "candidate_move": "e2e4",
            "top_moves": [{"move": "e2e4"}, {"move": "e2e3"}],
        },
        "otter": {
            "candidate_move": "g1f3",
            "top_moves": [{"move": "g1f3"}, {"move": "e2e4"}],
        },
    }

    disagreement = calculate_disagreement(mock_analyses)

    assert disagreement["unanimous_move"] is False
    assert disagreement["unique_moves_count"] == 3  # e2e4, d2d4, g1f3
    assert set(disagreement["unique_candidate_moves"]) == {"e2e4", "d2d4", "g1f3"}
    assert disagreement["top_moves_jaccard_overlap"] > 0.0
