"""Unit tests for multi-teacher dataset construction, target masks, and splitting."""

from pathlib import Path
import pytest
import torch

from mosaic.neural.dataset import (
    ChessMultiTeacherDataset,
    MultiTeacherRecord,
    build_multi_teacher_dataset,
    extract_player_disjoint_subset,
    split_dataset_game_disjoint,
)


@pytest.fixture
def sample_dataset():
    evals_path = Path("data/processed/experiments/009a_dragon_dry_run/specialist_evaluations.jsonl")
    sampled_path = Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl")
    records = build_multi_teacher_dataset(
        evaluations_path=evals_path,
        sampled_positions_path=sampled_path,
        max_positions=30,
    )
    return records


def test_dataset_record_schema(sample_dataset):
    """Verify MultiTeacherRecord structure and presence of target masks."""
    assert len(sample_dataset) == 30
    rec = sample_dataset[0]

    assert isinstance(rec, MultiTeacherRecord)
    assert rec.fen is not None
    assert rec.game_id is not None

    # Verify target masks are binary floats (1.0 or 0.0)
    for mask_name in [
        "mask_stockfish_policy",
        "mask_stockfish_value",
        "mask_maia_policy",
        "mask_otter_policy",
        "mask_lc0_policy",
        "mask_dragon_policy",
        "mask_human_policy",
        "mask_challenge",
    ]:
        val = getattr(rec, mask_name)
        assert val in (0.0, 1.0), f"Mask {mask_name} has invalid value {val}"


def test_game_disjoint_split_integrity(sample_dataset):
    """Verify that Train, Val, and Test partitions have zero overlapping game IDs."""
    train, val, test, manifest = split_dataset_game_disjoint(
        records=sample_dataset,
        train_ratio=0.6,
        val_ratio=0.2,
        test_ratio=0.2,
        seed=42,
    )

    train_games = set(manifest["train_games"])
    val_games = set(manifest["val_games"])
    test_games = set(manifest["test_games"])

    # Disjointness assertions
    assert train_games.isdisjoint(val_games), "Train and Val share game IDs!"
    assert train_games.isdisjoint(test_games), "Train and Test share game IDs!"
    assert val_games.isdisjoint(test_games), "Val and Test share game IDs!"

    # Position-level verification
    for r in train:
        assert r.game_id in train_games
    for r in val:
        assert r.game_id in val_games
    for r in test:
        assert r.game_id in test_games


def test_player_disjoint_extraction(sample_dataset):
    """Verify that the player-disjoint test subset has zero player overlap with train."""
    train, val, test, _ = split_dataset_game_disjoint(sample_dataset, seed=42)
    disjoint_test = extract_player_disjoint_subset(test, train)

    train_players = set()
    for r in train:
        if r.white_player:
            train_players.add(r.white_player.lower().strip())
        if r.black_player:
            train_players.add(r.black_player.lower().strip())

    for r in disjoint_test:
        if r.white_player:
            assert r.white_player.lower().strip() not in train_players
        if r.black_player:
            assert r.black_player.lower().strip() not in train_players


def test_torch_dataset_batches(sample_dataset):
    """Verify ChessMultiTeacherDataset yields correct tensor shapes and types."""
    ds = ChessMultiTeacherDataset(sample_dataset)
    assert len(ds) == len(sample_dataset)

    sample = ds[0]
    assert sample["board_tensor"].shape == (18, 8, 8)
    assert sample["board_tensor"].dtype == torch.float32
    assert sample["target_stockfish_move"].dtype == torch.long
    assert sample["mask_stockfish_policy"].dtype == torch.float32
