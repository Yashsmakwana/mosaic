"""Tests for MOSAIC Specialist Analysis Cache."""

import tempfile
from pathlib import Path
import chess
import pytest

from mosaic.cache.specialist_cache import SpecialistCache, compute_cache_key, normalize_fen
from mosaic.engines.base import EngineAnalysisResult, EngineEvaluation, TopMoveInfo


@pytest.fixture
def temp_cache_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_analysis():
    fen = chess.STARTING_FEN
    return EngineAnalysisResult(
        engine="stockfish",
        engine_version="Stockfish 19 Universal",
        position_fen=fen,
        candidate_move="e2e4",
        evaluation=EngineEvaluation(type="cp", value=25.0),
        depth=15,
        nodes=50000,
        time_ms=120.5,
        principal_variation=["e2e4", "e7e5", "g1f3"],
        top_moves=[
            TopMoveInfo(move="e2e4", score={"type": "cp", "value": 25.0}, pv=["e2e4", "e7e5"]),
            TopMoveInfo(move="d2d4", score={"type": "cp", "value": 20.0}, pv=["d2d4", "d7d5"]),
        ],
        engine_specific={"threads": 2, "hash_mb": 128},
        raw_output={"search_time_ms": 120.5},
    )


def test_deterministic_cache_key():
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    key1 = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:universal:size_12345",
        search_config={"depth": 15, "multipv": 5},
    )
    key2 = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:universal:size_12345",
        search_config={"depth": 15, "multipv": 5},
    )
    assert key1 == key2
    assert len(key1) == 64  # SHA-256 hex string


def test_cache_key_sensitivity_to_search_budget():
    fen = chess.STARTING_FEN
    key_depth_15 = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:universal",
        search_config={"depth": 15, "multipv": 5},
    )
    key_depth_8 = compute_cache_key(
        fen=fen,
        engine_name="stockfish",
        engine_version="Stockfish 19",
        model_identity="stockfish:universal",
        search_config={"depth": 8, "multipv": 5},
    )
    assert key_depth_15 != key_depth_8, "Changing depth must produce distinct cache key!"


def test_cache_key_sensitivity_to_model_weights():
    fen = chess.STARTING_FEN
    key_bt4 = compute_cache_key(
        fen=fen,
        engine_name="lc0",
        engine_version="Lc0 v0.32.1",
        model_identity="lc0:cuda-fp16:weights_bt4",
        search_config={"nodes": 150},
    )
    key_bt3 = compute_cache_key(
        fen=fen,
        engine_name="lc0",
        engine_version="Lc0 v0.32.1",
        model_identity="lc0:cuda-fp16:weights_bt3",
        search_config={"nodes": 150},
    )
    assert key_bt4 != key_bt3, "Changing network weights must produce distinct cache key!"


def test_cache_key_sensitivity_to_conditioning():
    fen = chess.STARTING_FEN
    key_history_a = compute_cache_key(
        fen=fen,
        engine_name="otter",
        engine_version="otter-15.3m",
        model_identity="otter:step995000",
        search_config={"multipv": 5},
        conditioning={"move_history": ["e2e4", "e7e5"], "white_elo": 1800},
    )
    key_history_b = compute_cache_key(
        fen=fen,
        engine_name="otter",
        engine_version="otter-15.3m",
        model_identity="otter:step995000",
        search_config={"multipv": 5},
        conditioning={"move_history": ["d2d4", "d7d5"], "white_elo": 1800},
    )
    assert key_history_a != key_history_b, "Changing move history conditioning must produce distinct cache key!"


def test_cache_hit_and_miss_lifecycle(temp_cache_dir, sample_analysis):
    cache = SpecialistCache(cache_dir=temp_cache_dir)
    fen = sample_analysis.position_fen
    key = compute_cache_key(
        fen=fen,
        engine_name=sample_analysis.engine,
        engine_version=sample_analysis.engine_version,
        model_identity="stockfish:universal",
        search_config={"depth": 15, "multipv": 5},
    )

    # Initial query -> Miss
    res1 = cache.get(key, "stockfish")
    assert res1 is None
    assert cache.get_stats()["misses"] == 1
    assert cache.get_stats()["hits"] == 0

    # Store analysis
    cache.put(key, "stockfish", sample_analysis, inference_time_ms=120.5)

    # Subsequent query -> Hit
    res2 = cache.get(key, "stockfish")
    assert res2 is not None
    assert res2.candidate_move == "e2e4"
    assert res2.evaluation.value == 25.0
    assert cache.get_stats()["hits"] == 1
    assert cache.get_stats()["hit_rate_pct"] == 50.0
    assert cache.get_stats()["estimated_time_saved_seconds"] > 0.1


def test_provenance_preservation_in_cached_record(temp_cache_dir, sample_analysis):
    cache = SpecialistCache(cache_dir=temp_cache_dir)
    key = "test_key_provenance_123"
    cache.put(key, "stockfish", sample_analysis, inference_time_ms=250.0)

    cached_res = cache.get(key, "stockfish")
    assert cached_res is not None
    assert cached_res.engine == sample_analysis.engine
    assert cached_res.engine_version == sample_analysis.engine_version
    assert cached_res.position_fen == sample_analysis.position_fen
    assert cached_res.candidate_move == sample_analysis.candidate_move
    assert len(cached_res.top_moves) == len(sample_analysis.top_moves)

    # Raw output holds cached flag & key
    assert cached_res.raw_output.get("cached") is True
    assert cached_res.raw_output.get("cache_key") == key


def test_cache_invalidation_and_clear(temp_cache_dir, sample_analysis):
    cache = SpecialistCache(cache_dir=temp_cache_dir)
    key = "test_clear_key"
    cache.put(key, "stockfish", sample_analysis)
    assert cache.get(key, "stockfish") is not None

    cache.clear()
    assert cache.get(key, "stockfish") is None
    assert cache.get_stats()["total_queries"] == 1
    assert cache.get_stats()["hits"] == 0
