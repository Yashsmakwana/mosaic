"""Tests for Experiment 007 batch management, crash-safe checkpointing, and clean resumability."""

import json
from pathlib import Path
import shutil
import tempfile
import pytest

import chess
import chess.pgn

from mosaic.curation.batch_manager import BatchManager
from mosaic.curation.curator import StreamingCurator


SYNTHETIC_GAMES_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_01"]
[Date "2018.01.01"]
[White "PlayerWhite1"]
[Black "PlayerBlack1"]
[Result "1-0"]
[WhiteElo "1900"]
[BlackElo "1850"]
[TimeControl "180+2"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:58] } 2... Nc6 { [%clk 0:02:57] } 3. Bb5 { [%clk 0:02:55] } 3... a6 { [%clk 0:02:55] } 4. Ba4 { [%clk 0:02:54] } 4... Nf6 { [%clk 0:02:52] } 5. O-O { [%clk 0:02:50] } 5... Be7 { [%clk 0:02:49] } 6. Re1 { [%clk 0:02:48] } 6... b5 { [%clk 0:02:45] } 7. Bb3 { [%clk 0:02:47] } 7... d6 { [%clk 0:02:40] } 8. c3 { [%clk 0:02:44] } 8... O-O { [%clk 0:02:35] } 9. h3 { [%clk 0:02:40] } 9... Nb8 { [%clk 0:02:30] } 10. d4 { [%clk 0:02:38] } 10... Nbd7 { [%clk 0:02:25] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_02"]
[Date "2018.01.01"]
[White "PlayerWhite2"]
[Black "PlayerBlack2"]
[Result "0-1"]
[WhiteElo "2100"]
[BlackElo "2050"]
[TimeControl "300+0"]
[Termination "Normal"]

1. d4 { [%clk 0:05:00] } 1... Nf6 { [%clk 0:05:00] } 2. c4 { [%clk 0:04:58] } 2... e6 { [%clk 0:04:58] } 3. Nc3 { [%clk 0:04:56] } 3... Bb4 { [%clk 0:04:55] } 4. e3 { [%clk 0:04:54] } 4... O-O { [%clk 0:04:50] } 5. Bd3 { [%clk 0:04:50] } 5... d5 { [%clk 0:04:45] } 6. Nf3 { [%clk 0:04:47] } 6... c5 { [%clk 0:04:40] } 7. O-O { [%clk 0:04:44] } 7... Nc6 { [%clk 0:04:35] } 8. a3 { [%clk 0:04:40] } 8... Bxc3 { [%clk 0:04:30] } 9. bxc3 { [%clk 0:04:38] } 9... dxc4 { [%clk 0:04:25] } 10. Bxc4 { [%clk 0:04:35] } 10... Qc7 { [%clk 0:04:20] } 0-1

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_03"]
[Date "2018.01.01"]
[White "PlayerWhite3"]
[Black "PlayerBlack3"]
[Result "1-0"]
[WhiteElo "1750"]
[BlackElo "1700"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... c5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:58] } 2... d6 { [%clk 0:02:57] } 3. d4 { [%clk 0:02:55] } 3... cxd4 { [%clk 0:02:55] } 4. Nxd4 { [%clk 0:02:54] } 4... Nf6 { [%clk 0:02:50] } 5. Nc3 { [%clk 0:02:52] } 5... a6 { [%clk 0:02:45] } 6. Be3 { [%clk 0:02:49] } 6... e5 { [%clk 0:02:40] } 7. Nb3 { [%clk 0:02:45] } 7... Be6 { [%clk 0:02:35] } 8. f3 { [%clk 0:02:40] } 8... Nbd7 { [%clk 0:02:30] } 9. Qd2 { [%clk 0:02:35] } 9... b5 { [%clk 0:02:25] } 10. O-O-O { [%clk 0:02:30] } 10... Be7 { [%clk 0:02:20] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_04"]
[Date "2018.01.01"]
[White "PlayerWhite4"]
[Black "PlayerBlack4"]
[Result "1/2-1/2"]
[WhiteElo "1600"]
[BlackElo "1620"]
[TimeControl "180+2"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e6 { [%clk 0:03:00] } 2. d4 { [%clk 0:02:59] } 2... d5 { [%clk 0:02:58] } 3. Nc3 { [%clk 0:02:57] } 3... Nf6 { [%clk 0:02:55] } 4. Bg5 { [%clk 0:02:55] } 4... Be7 { [%clk 0:02:50] } 5. e5 { [%clk 0:02:52] } 5... Nfd7 { [%clk 0:02:45] } 6. h4 { [%clk 0:02:50] } 6... c5 { [%clk 0:02:40] } 7. Bxe7 { [%clk 0:02:45] } 7... Kxe7 { [%clk 0:02:35] } 8. Nf3 { [%clk 0:02:40] } 8... Nc6 { [%clk 0:02:30] } 9. dxc5 { [%clk 0:02:35] } 9... Ndxe5 { [%clk 0:02:25] } 10. Nxe5 { [%clk 0:02:30] } 10... Nxe5 { [%clk 0:02:20] } 1/2-1/2

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_05"]
[Date "2018.01.01"]
[White "PlayerWhite5"]
[Black "PlayerBlack5"]
[Result "1-0"]
[WhiteElo "1800"]
[BlackElo "1820"]
[TimeControl "300+0"]
[Termination "Time forfeit"]

1. c4 { [%clk 0:05:00] } 1... e5 { [%clk 0:05:00] } 2. Nc3 { [%clk 0:04:58] } 2... Nf6 { [%clk 0:04:57] } 3. Nf3 { [%clk 0:04:55] } 3... Nc6 { [%clk 0:04:54] } 4. g3 { [%clk 0:04:52] } 4... d5 { [%clk 0:04:50] } 5. cxd5 { [%clk 0:04:50] } 5... Nxd5 { [%clk 0:04:45] } 6. Bg2 { [%clk 0:04:48] } 6... Nb6 { [%clk 0:04:40] } 7. O-O { [%clk 0:04:45] } 7... Be7 { [%clk 0:04:35] } 8. a3 { [%clk 0:04:40] } 8... O-O { [%clk 0:04:30] } 9. b4 { [%clk 0:04:35] } 9... Be6 { [%clk 0:04:25] } 10. d3 { [%clk 0:04:30] } 10... f6 { [%clk 0:04:15] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_06"]
[Date "2018.01.01"]
[White "PlayerWhite6"]
[Black "PlayerBlack6"]
[Result "0-1"]
[WhiteElo "2000"]
[BlackElo "1980"]
[TimeControl "180+0"]
[Termination "Normal"]

1. d4 { [%clk 0:03:00] } 1... d5 { [%clk 0:03:00] } 2. c4 { [%clk 0:02:58] } 2... c6 { [%clk 0:02:58] } 3. Nf3 { [%clk 0:02:55] } 3... Nf6 { [%clk 0:02:56] } 4. Nc3 { [%clk 0:02:52] } 4... e6 { [%clk 0:02:53] } 5. e3 { [%clk 0:02:50] } 5... Nbd7 { [%clk 0:02:50] } 6. Bd3 { [%clk 0:02:47] } 6... dxc4 { [%clk 0:02:45] } 7. Bxc4 { [%clk 0:02:45] } 7... b5 { [%clk 0:02:40] } 8. Bd3 { [%clk 0:02:42] } 8... Bb7 { [%clk 0:02:35] } 9. O-O { [%clk 0:02:38] } 9... a6 { [%clk 0:02:30] } 10. e4 { [%clk 0:02:35] } 10... c5 { [%clk 0:02:25] } 0-1

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_07"]
[Date "2018.01.01"]
[White "PlayerWhite7"]
[Black "PlayerBlack7"]
[Result "1-0"]
[WhiteElo "2200"]
[BlackElo "2150"]
[TimeControl "180+2"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... c6 { [%clk 0:03:00] } 2. d4 { [%clk 0:02:59] } 2... d5 { [%clk 0:02:58] } 3. Nc3 { [%clk 0:02:57] } 3... dxe4 { [%clk 0:02:56] } 4. Nxe4 { [%clk 0:02:55] } 4... Bf5 { [%clk 0:02:54] } 5. Ng3 { [%clk 0:02:53] } 5... Bg6 { [%clk 0:02:52] } 6. h4 { [%clk 0:02:51] } 6... h6 { [%clk 0:02:48] } 7. Nf3 { [%clk 0:02:49] } 7... Nd7 { [%clk 0:02:45] } 8. h5 { [%clk 0:02:47] } 8... Bh7 { [%clk 0:02:40] } 9. Bd3 { [%clk 0:02:45] } 9... Bxd3 { [%clk 0:02:35] } 10. Qxd3 { [%clk 0:02:43] } 10... e6 { [%clk 0:02:30] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_08"]
[Date "2018.01.01"]
[White "PlayerWhite8"]
[Black "PlayerBlack8"]
[Result "1/2-1/2"]
[WhiteElo "1700"]
[BlackElo "1720"]
[TimeControl "300+0"]
[Termination "Normal"]

1. Nf3 { [%clk 0:05:00] } 1... Nf6 { [%clk 0:05:00] } 2. g3 { [%clk 0:04:58] } 2... g6 { [%clk 0:04:58] } 3. Bg2 { [%clk 0:04:56] } 3... Bg7 { [%clk 0:04:55] } 4. O-O { [%clk 0:04:54] } 4... O-O { [%clk 0:04:50] } 5. d3 { [%clk 0:04:52] } 5... d6 { [%clk 0:04:45] } 6. e4 { [%clk 0:04:48] } 6... c5 { [%clk 0:04:40] } 7. Nc3 { [%clk 0:04:45] } 7... Nc6 { [%clk 0:04:35] } 8. h3 { [%clk 0:04:40] } 8... Rb8 { [%clk 0:04:30] } 9. Be3 { [%clk 0:04:35] } 9... b5 { [%clk 0:04:25] } 10. Qd2 { [%clk 0:04:30] } 10... b4 { [%clk 0:04:20] } 1/2-1/2

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_09"]
[Date "2018.01.01"]
[White "PlayerWhite9"]
[Black "PlayerBlack9"]
[Result "1-0"]
[WhiteElo "1650"]
[BlackElo "1680"]
[TimeControl "180+0"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... d6 { [%clk 0:03:00] } 2. d4 { [%clk 0:02:58] } 2... Nf6 { [%clk 0:02:57] } 3. Nc3 { [%clk 0:02:55] } 3... g6 { [%clk 0:02:54] } 4. Be3 { [%clk 0:02:52] } 4... c6 { [%clk 0:02:50] } 5. Qd2 { [%clk 0:02:50] } 5... b5 { [%clk 0:02:45] } 6. f3 { [%clk 0:02:47] } 6... Nbd7 { [%clk 0:02:40] } 7. O-O-O { [%clk 0:02:44] } 7... Nb6 { [%clk 0:02:35] } 8. g4 { [%clk 0:02:40] } 8... h5 { [%clk 0:02:30] } 9. g5 { [%clk 0:02:37] } 9... Nfd7 { [%clk 0:02:25] } 10. f4 { [%clk 0:02:34] } 10... b4 { [%clk 0:02:20] } 1-0

[Event "Rated Blitz game"]
[Site "https://lichess.org/batch_game_10"]
[Date "2018.01.01"]
[White "PlayerWhite10"]
[Black "PlayerBlack10"]
[Result "0-1"]
[WhiteElo "1920"]
[BlackElo "1950"]
[TimeControl "180+2"]
[Termination "Time forfeit"]

1. d4 { [%clk 0:03:00] } 1... Nf6 { [%clk 0:03:00] } 2. c4 { [%clk 0:02:58] } 2... g6 { [%clk 0:02:58] } 3. Nc3 { [%clk 0:02:55] } 3... Bg7 { [%clk 0:02:56] } 4. e4 { [%clk 0:02:53] } 4... d6 { [%clk 0:02:54] } 5. Nf3 { [%clk 0:02:50] } 5... O-O { [%clk 0:02:50] } 6. Be2 { [%clk 0:02:48] } 6... e5 { [%clk 0:02:45] } 7. O-O { [%clk 0:02:45] } 7... Nc6 { [%clk 0:02:40] } 8. d5 { [%clk 0:02:42] } 8... Ne7 { [%clk 0:02:35] } 9. Ne1 { [%clk 0:02:39] } 9... Nd7 { [%clk 0:02:30] } 10. Nd3 { [%clk 0:02:35] } 10... f5 { [%clk 0:02:25] } 0-1
"""


@pytest.fixture
def synthetic_pgn_file(tmp_path: Path) -> Path:
    """Creates a temporary PGN file containing 10 synthetic games."""
    pgn_path = tmp_path / "synthetic_10_games.pgn"
    pgn_path.write_text(SYNTHETIC_GAMES_PGN.strip(), encoding="utf-8")
    return pgn_path


def test_batch_manager_initialization_and_manifest(tmp_path: Path):
    """Verify BatchManager initializes manifest and creates required directory structure."""
    out_dir = tmp_path / "output_test"
    mgr = BatchManager(out_dir)

    assert mgr.manifest_path.exists()
    assert mgr.checkpoints_dir.exists()
    assert mgr.batches_dir.exists()
    assert mgr.reports_dir.exists()

    status = mgr.get_status()
    assert status["completed_batches_count"] == 0
    assert status["next_batch_id"] == "007_BATCH_01"
    assert status["current_stream_game_index"] == 0
    assert status["total_games_scanned"] == 0


def test_two_batch_execution_resumability_and_deduplication(
    synthetic_pgn_file: Path, tmp_path: Path
):
    """Test sequential batch execution: Batch 1 processes 5 games, Batch 2 resumes and finishes."""
    out_dir = tmp_path / "curation_run"
    curator = StreamingCurator(
        openings_zip_path=Path("Assets/chess-openings-master.zip"),
        target_positions=50,
        positions_per_game_max=2,
    )

    # 1. Execute Batch 1 (limit to exactly 5 games)
    b1_record, b1_stats = curator.run_batch(
        archive_path=synthetic_pgn_file,
        batch_id="007_BATCH_01",
        output_dir=out_dir,
        max_batch_duration_seconds=60.0,
        max_games_this_batch=5,
    )

    assert b1_record.batch_id == "007_BATCH_01"
    assert b1_record.start_game_index == 0
    assert b1_record.end_game_index == 5
    assert b1_record.games_scanned == 5
    assert b1_record.games_valid == 5
    assert b1_record.positions_retained > 0

    # Verify Batch 1 artifacts
    mgr = BatchManager(out_dir)
    assert (out_dir / "checkpoints" / "checkpoint_007_BATCH_01.json").exists()
    assert (out_dir / "checkpoints" / "latest_checkpoint.json").exists()
    assert (out_dir / "batches" / "007_BATCH_01_positions.jsonl").exists()
    assert (out_dir / "batch_reports" / "report_007_BATCH_01.md").exists()
    assert (out_dir / "experiment_007_curated_positions.jsonl").exists()

    status_after_b1 = mgr.get_status()
    assert status_after_b1["completed_batches_count"] == 1
    assert status_after_b1["current_stream_game_index"] == 5
    assert status_after_b1["next_batch_id"] == "007_BATCH_02"

    # 2. Execute Batch 2 via resume (no batch_id specified, should auto-derive 007_BATCH_02)
    b2_curator = StreamingCurator(
        openings_zip_path=Path("Assets/chess-openings-master.zip"),
        target_positions=50,
        positions_per_game_max=2,
    )
    b2_record, b2_stats = b2_curator.run_batch(
        archive_path=synthetic_pgn_file,
        batch_id=None,  # Auto-derive next
        output_dir=out_dir,
        max_batch_duration_seconds=60.0,
        max_games_this_batch=5,
    )

    assert b2_record.batch_id == "007_BATCH_02"
    assert b2_record.start_game_index == 5
    assert b2_record.end_game_index == 10
    assert b2_record.games_scanned == 5
    assert b2_record.games_valid == 5
    assert b2_record.positions_retained > 0

    # 3. Assert zero duplicate games across batches
    status_final = mgr.get_status()
    assert status_final["completed_batches_count"] == 2
    assert status_final["current_stream_game_index"] == 10
    assert status_final["total_games_scanned"] == 10
    assert status_final["total_games_valid"] == 10

    # 4. Assert zero duplicate positions in consolidated dataset
    consolidated_path = out_dir / "experiment_007_curated_positions.jsonl"
    seen_pos_ids = set()
    seen_fens = set()
    total_positions_read = 0

    with open(consolidated_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                pos_id = rec["position_id"]
                fen = rec["fen"]
                assert pos_id not in seen_pos_ids, f"Duplicate position ID found: {pos_id}"
                seen_pos_ids.add(pos_id)
                seen_fens.add(fen)
                total_positions_read += 1

    assert total_positions_read == status_final["total_positions_curated"]
    assert total_positions_read == (b1_record.positions_retained + b2_record.positions_retained)


def test_crash_recovery_on_incomplete_temp_file(tmp_path: Path):
    """Verify that an interrupted write (.tmp file) does not corrupt checkpoint loading or manifest."""
    out_dir = tmp_path / "crash_test"
    mgr = BatchManager(out_dir)

    # Simulate an incomplete crash file left behind
    corrupt_tmp = out_dir / "checkpoints" / "checkpoint_007_BATCH_01.json.tmp"
    corrupt_tmp.write_text("{\"corrupted_json\": true", encoding="utf-8")

    # Manager should still report healthy state without crashing
    ckpt = mgr.load_latest_checkpoint()
    assert ckpt is None
    status = mgr.get_status()
    assert status["completed_batches_count"] == 0
    assert status["next_batch_id"] == "007_BATCH_01"
