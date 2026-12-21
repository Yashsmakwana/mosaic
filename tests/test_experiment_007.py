"""Tests for MOSAIC Experiment 007 — Human State Curation & Behavioral Dataset Scaling."""

import io
from pathlib import Path
import pytest
import chess
import chess.pgn

from mosaic.curation.curator import CuratedPositionRecord, StreamingCurator, parse_clock_seconds
from mosaic.curation.diversity import (
    BehavioralValueScore,
    BehavioralValueScorer,
    StrategicDiversityFilter,
    StratumKey,
    classify_rating_tier,
    classify_speed_tier,
)
from mosaic.curation.features import (
    LightweightStateFeatureExtractor,
    LightweightStateFeatures,
)
from mosaic.curation.openings import OpeningClassifier
from mosaic.curation.player_profiler import PlayerProfile, PlayerProfiler


OPENINGS_ZIP = Path("Assets") / "chess-openings-master.zip"
if not OPENINGS_ZIP.exists():
    OPENINGS_ZIP = Path(__file__).resolve().parents[1] / "Assets" / "chess-openings-master.zip"


@pytest.mark.skipif(not OPENINGS_ZIP.exists(), reason="Requires local Assets/chess-openings-master.zip")
def test_opening_classifier_trie():
    """Verify in-memory prefix Trie loading and exact/longest prefix matching."""
    classifier = OpeningClassifier.from_zip(OPENINGS_ZIP)
    assert len(classifier) > 3000

    # Test Sicilian Najdorf: 1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6
    najdorf_moves = ["e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6"]
    match = classifier.classify(najdorf_moves)
    assert match.eco == "B90"
    assert "Sicilian" in match.name
    assert "Sicilian" in match.family
    assert match.matched_ply >= 9

    # Test French Defense: 1. e4 e6
    french_moves = ["e2e4", "e7e6"]
    match_french = classifier.classify(french_moves)
    assert "French" in match_french.family
    assert match_french.eco.startswith("C")

    # Test rare/unusual move
    unknown_moves = ["a2a3", "h7h6", "b2b3"]
    match_unknown = classifier.classify(unknown_moves)
    assert isinstance(match_unknown.family, str)
    assert match_unknown.ply_depth >= 1


def test_lightweight_feature_extraction_start_pos():
    """Verify feature extractor on standard starting position."""
    board = chess.Board()
    extractor = LightweightStateFeatureExtractor()
    features = extractor.extract(board, ply=1)

    assert features.ply == 1
    assert features.game_phase == "opening"
    assert features.legal_moves_count == 20
    assert not features.is_check
    assert not features.is_game_over
    assert features.material_balance == 0
    assert features.pawns_count == 16
    assert features.queens_count == 2
    assert features.rooks_count == 4
    assert not features.opposite_colored_bishops
    assert features.pawn_islands_white == 1
    assert features.pawn_islands_black == 1
    assert features.tactical_tension_score == 0

    vec = features.to_vector()
    assert len(vec) == 24
    for val in vec:
        assert -1.0 <= val <= 1.0


def test_lightweight_feature_extraction_complex_pos():
    """Verify feature extractor on a sharp tactical middlegame."""
    # Sharp position with tension, checks, hanging pieces, and imbalances
    fen = "r1b2rk1/pp3ppp/2n1pn2/q1bp4/2P5/1PN2NP1/PB1QPPBP/R4RK1 b - - 4 11"
    board = chess.Board(fen)
    extractor = LightweightStateFeatureExtractor()
    features = extractor.extract(board, ply=22)

    assert features.ply == 22
    assert features.game_phase in {"early_middlegame", "late_middlegame"}
    assert features.legal_moves_count > 20
    assert features.tactical_tension_score > 0
    assert features.pawn_structure_archetype in {
        "endgame_pawn_skeleton",
        "french_caro_structure",
        "sicilian_structure",
        "kings_indian_structure",
        "closed_center_chain",
        "central_tension_dynamic",
        "open_files_fluid",
        "symmetrical_center",
        "complex_flexible",
    }
    vec = features.to_vector()
    assert len(vec) == 24


def test_player_profiler_sample_guardrails():
    """Verify strict sample sufficiency threshold (N >= 5 games) and absence of premature weakness claims."""
    profiler = PlayerProfiler(min_sample_threshold=5)

    # 1. Player with only 2 games (< 5 games)
    for _ in range(2):
        profiler.record_game(
            player_name="Novice123",
            color="black",
            elo=1450,
            time_control="300+0",
            result="1-0",  # lost
            termination="Normal",
            opening_family="French",
            eco="C00",
        )

    prof_small = profiler.get_profile("Novice123")
    assert prof_small is not None
    assert prof_small.games_recorded == 2
    assert not prof_small.is_statistically_actionable
    assert prof_small.sample_sufficiency_status == "INSUFFICIENT_SAMPLE"
    assert len(prof_small.candidate_weakness_signals) == 1
    assert prof_small.candidate_weakness_signals[0]["signal_type"] == "insufficient_sample_notice"

    # 2. Player with 6 games (>= 5 games) with systematic loss in French Defense
    for _ in range(6):
        profiler.record_game(
            player_name="Veteran456",
            color="black",
            elo=1950,
            time_control="180+2",
            result="1-0",  # 100% loss
            termination="Time forfeit",
            opening_family="French",
            eco="C02",
        )

    prof_large = profiler.get_profile("Veteran456")
    assert prof_large is not None
    assert prof_large.games_recorded == 6
    assert prof_large.is_statistically_actionable
    assert prof_large.sample_sufficiency_status == "SUFFICIENT"
    # Should flag opening underperformance and time forfeit vulnerability
    signal_types = [s["signal_type"] for s in prof_large.candidate_weakness_signals]
    assert "opening_family_underperformance" in signal_types
    assert "time_forfeit_vulnerability" in signal_types


def test_behavioral_scoring_and_diversity_filter():
    """Verify behavioral value scoring and multi-dimensional spatial diversity filtering."""
    board_opening = chess.Board()
    extractor = LightweightStateFeatureExtractor()
    feat_opening = extractor.extract(board_opening, ply=1)

    # Opening position should have lower behavioral score
    beh_opening = BehavioralValueScorer.score(feat_opening, board_opening)
    assert beh_opening.total_score < 0.50

    # Sharp middlegame position
    fen = "r1b2rk1/pp3ppp/2n1pn2/q1bp4/2P5/1PN2NP1/PB1QPPBP/R4RK1 b - - 4 11"
    board_mid = chess.Board(fen)
    feat_mid = extractor.extract(board_mid, ply=22)
    beh_mid = BehavioralValueScorer.score(feat_mid, board_mid)
    assert beh_mid.total_score > beh_opening.total_score

    # Diversity filter evaluation
    div_filter = StrategicDiversityFilter(target_positions=10, min_behavioral_score=0.20)
    should_retain, utility, meta = div_filter.evaluate_candidate(
        features=feat_mid,
        board=board_mid,
        opening_family="English",
        rating_tier="advanced",
        speed_tier="blitz",
    )
    assert should_retain is True
    assert utility > 0.40
    assert "retained" in meta["decision"]

    # Commit and check stats
    div_filter.commit_retained(
        features=feat_mid,
        opening_family="English",
        rating_tier="advanced",
        speed_tier="blitz",
    )
    summary = div_filter.get_diversity_summary()
    assert summary["retained_count"] == 1
    assert "English" in summary["opening_family_distribution"]


def test_clock_parser():
    """Verify clock string parsing from PGN comments."""
    assert parse_clock_seconds("[%clk 0:03:15]") == 195.0
    assert parse_clock_seconds("[%clk 1:30:00]") == 5400.0
    assert parse_clock_seconds("[%clk 0:00:22.5]") == 22.5
    assert parse_clock_seconds("No clock here") is None
    assert parse_clock_seconds("") is None


@pytest.mark.skipif(not OPENINGS_ZIP.exists(), reason="Requires local Assets/chess-openings-master.zip")
def test_streaming_curator_on_synthetic_pgn():
    """Verify end-to-end streaming curation on a synthetic PGN string."""
    synthetic_pgn = """[Event "Rated Blitz game"]
[Site "https://lichess.org/test1234"]
[Date "2018.01.01"]
[White "PlayerWhite"]
[Black "PlayerBlack"]
[Result "1-0"]
[WhiteElo "1850"]
[BlackElo "1820"]
[TimeControl "300+0"]
[Termination "Normal"]

1. e4 { [%clk 0:05:00] } 1... c5 { [%clk 0:05:00] } 2. Nf3 { [%clk 0:04:58] } 2... d6 { [%clk 0:04:55] }
3. d4 { [%clk 0:04:50] } 3... cxd4 { [%clk 0:04:50] } 4. Nxd4 { [%clk 0:04:48] } 4... Nf6 { [%clk 0:04:45] }
5. Nc3 { [%clk 0:04:40] } 5... a6 { [%clk 0:04:35] } 6. Be3 { [%clk 0:04:30] } 6... e5 { [%clk 0:04:25] }
7. Nb3 { [%clk 0:04:20] } 7... Be6 { [%clk 0:04:15] } 8. Qd2 { [%clk 0:04:10] } 8... Nbd7 { [%clk 0:04:05] }
9. f3 { [%clk 0:04:00] } 9... h5 { [%clk 0:03:55] } 10. O-O-O { [%clk 0:03:50] } 10... Be7 { [%clk 0:03:45] }
11. Kb1 { [%clk 0:03:40] } 11... Rc8 { [%clk 0:03:35] } 12. Nd5 { [%clk 0:03:30] } 12... Bxd5 { [%clk 0:03:25] }
13. exd5 { [%clk 0:03:20] } 13... Nb6 { [%clk 0:03:15] } 14. Bxb6 { [%clk 0:03:10] } 14... Qxb6 { [%clk 0:03:05] }
15. Bd3 { [%clk 0:03:00] } 15... g6 { [%clk 0:02:55] } 1-0
"""
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".pgn", delete=False) as f:
        f.write(synthetic_pgn)
        temp_pgn = Path(f.name)

    try:
        curator = StreamingCurator(
            openings_zip_path=OPENINGS_ZIP,
            target_positions=5,
            max_games_scan=10,
            positions_per_game_max=2,
            min_game_plies=16,
        )

        retained, stats = curator.curate_archive(temp_pgn)

        assert stats["games_scanned"] == 1
        assert stats["games_valid"] == 1
        assert len(retained) > 0
        rec = retained[0]
        assert rec.game_id == "test1234"
        assert rec.white_player == "PlayerWhite"
        assert rec.black_player == "PlayerBlack"
        assert "Sicilian" in rec.opening_family
        assert rec.speed_tier == "blitz"
        assert rec.rating_tier == "advanced"
        assert len(rec.feature_vector_24d) == 24
        assert rec.composite_utility > 0
        assert rec.retention_rationale != ""
    finally:
        if temp_pgn.exists():
            temp_pgn.unlink()
