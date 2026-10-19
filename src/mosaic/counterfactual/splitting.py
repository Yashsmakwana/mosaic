"""Deterministic game-level dataset partitioning for MOSAIC experiments.

Guarantees disjoint train, validation, and test splits grouped strictly by game_id
to prevent data leakage across correlated positions from the same game.
"""

import json
from pathlib import Path
import random
from typing import Any, Dict, List, Set, Tuple


def deterministic_game_split(
    game_ids: List[str],
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> Tuple[List[str], List[str], List[str]]:
    """Partition game identifiers into disjoint train, val, and test sets.

    Args:
        game_ids: List or collection of game IDs.
        seed: Random seed for deterministic reproducibility.
        train_ratio: Proportion of games allocated to training (default 0.60).
        val_ratio: Proportion of games allocated to validation (default 0.20).
        test_ratio: Proportion of games allocated to testing (default 0.20).

    Returns:
        Tuple of (train_games, validation_games, test_games).
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-5:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")

    unique_games = sorted(list(set(game_ids)))
    rng = random.Random(seed)
    shuffled = list(unique_games)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    train_games = sorted(shuffled[:n_train])
    val_games = sorted(shuffled[n_train : n_train + n_val])
    test_games = sorted(shuffled[n_train + n_val :])

    return train_games, val_games, test_games


def partition_records(
    records: List[Dict[str, Any]],
    train_games: Set[str],
    val_games: Set[str],
    test_games: Set[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split record dictionaries into train, val, and test based on game_id.

    Args:
        records: List of dictionaries each containing a 'game_id' key.
        train_games: Set of game IDs belonging to the train split.
        val_games: Set of game IDs belonging to the val split.
        test_games: Set of game IDs belonging to the test split.

    Returns:
        Tuple of (train_records, val_records, test_records).
    """
    train_recs = [r for r in records if r.get("game_id") in train_games]
    val_recs = [r for r in records if r.get("game_id") in val_games]
    test_recs = [r for r in records if r.get("game_id") in test_games]
    return train_recs, val_recs, test_recs


def save_game_splits(
    output_dir: Path,
    train_games: List[str],
    val_games: List[str],
    test_games: List[str],
    seed: int = 42,
) -> None:
    """Save game ID split manifests as human-readable JSON files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "train_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "count": len(train_games), "game_ids": train_games}, f, indent=2)
    with open(output_dir / "validation_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "count": len(val_games), "game_ids": val_games}, f, indent=2)
    with open(output_dir / "test_games.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "count": len(test_games), "game_ids": test_games}, f, indent=2)
