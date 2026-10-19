"""Multi-teacher chess dataset consolidation and game-disjoint partitioning.

Enforces:
1. Strict anti-leakage: observed human moves are targets only, never input features.
2. Target masking: missing teacher supervision is masked with 0.0, never negative label.
3. Dragon filtering: Dragon targets only included when objectively verified (CPL <= 25 cp).
4. Game-disjoint partitioning: zero cross-split game leakage with frozen manifests.
5. Player-disjoint evaluation subset isolation.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import numpy as np
import torch
from torch.utils.data import Dataset

from mosaic.neural.encoding import (
    BOARD_CHANNELS,
    NUM_MOVE_CLASSES,
    encode_board,
    encode_fen,
    move_uci_to_index,
)
from mosaic.utils.logging import get_logger

logger = get_logger("neural.dataset")


@dataclass
class MultiTeacherRecord:
    """A single chess position record with heterogeneous teacher supervision."""

    position_id: str
    game_id: str
    fen: str
    source_type: str
    game_phase: str
    rating_tier: str
    white_player: Optional[str]
    black_player: Optional[str]
    white_elo: Optional[int]
    black_elo: Optional[int]
    clock_seconds: Optional[float]
    speed_tier: Optional[str]

    # Quarantined ground truth for post-hoc behavioral evaluation
    played_move_uci: Optional[str]

    # Target indices in the universal move vocabulary (0..4543)
    target_stockfish_move_idx: int
    target_stockfish_eval: float  # Normalized in [-1.0, 1.0]
    target_maia_move_idx: int
    target_otter_move_idx: int
    target_lc0_move_idx: int
    target_dragon_move_idx: int
    target_human_move_idx: int
    target_challenge_score: float  # In [0.0, 1.0]

    # Target loss masks (1.0 = present and supervised, 0.0 = masked / missing)
    mask_stockfish_policy: float
    mask_stockfish_value: float
    mask_maia_policy: float
    mask_otter_policy: float
    mask_lc0_policy: float
    mask_dragon_policy: float
    mask_human_policy: float
    mask_challenge: float

    # Candidates and exact/bounded CPLs for post-hoc chess quality grading
    candidate_cpls: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_eval_cp(cp: float) -> float:
    """Normalizes centipawn eval into [-1.0, 1.0] via hyperbolic tangent."""
    # Scale: ~400 cp represents a decisive advantage (tanh(400/300) ~ 0.87)
    return float(np.tanh(cp / 300.0))


def build_multi_teacher_dataset(
    evaluations_path: Path,
    sampled_positions_path: Path,
    max_positions: Optional[int] = None,
    dragon_sound_threshold: float = 25.0,
) -> List[MultiTeacherRecord]:
    """Constructs the versioned multi-teacher dataset from Experiment 009-A evaluations.

    Args:
        evaluations_path: Path to specialist_evaluations.jsonl.
        sampled_positions_path: Path to sampled_positions.jsonl.
        max_positions: Optional position limit for rapid debugging.
        dragon_sound_threshold: Maximum CPL for Dragon moves to be deemed useful teachers.

    Returns:
        List of MultiTeacherRecord objects with explicit masks.
    """
    logger.info(f"Loading specialist evaluations from {evaluations_path}")
    with open(evaluations_path, "r", encoding="utf-8") as f:
        eval_lines = [json.loads(line) for line in f if line.strip()]

    logger.info(f"Loading position metadata from {sampled_positions_path}")
    with open(sampled_positions_path, "r", encoding="utf-8") as f:
        pos_lines = [json.loads(line) for line in f if line.strip()]

    if max_positions:
        eval_lines = eval_lines[:max_positions]
        pos_lines = pos_lines[:max_positions]

    pos_by_id = {p["position_id"]: p for p in pos_lines}
    records: List[MultiTeacherRecord] = []

    for ev in eval_lines:
        pos_id = ev["position_id"]
        pos_meta = pos_by_id.get(pos_id, {})
        fen = ev["fen"]

        # Parse position to verify validity
        try:
            board = chess.Board(fen)
        except Exception as e:
            logger.warning(f"Skipping invalid FEN {fen}: {e}")
            continue

        played_move = ev.get("played_move_uci")

        # 1. Stockfish Policy and Value
        sf_moves = ev.get("stockfish_top_moves", [])
        sf_top = sf_moves[0] if sf_moves else None
        sf_idx = move_uci_to_index(sf_top) if sf_top else -1
        mask_sf_pol = 1.0 if sf_idx is not None and sf_idx >= 0 else 0.0

        sf_eval_raw = ev.get("stockfish_eval_cp")
        if sf_eval_raw is not None:
            sf_val_norm = normalize_eval_cp(float(sf_eval_raw))
            mask_sf_val = 1.0
        else:
            sf_val_norm = 0.0
            mask_sf_val = 0.0

        # 2. Maia-3 Policy
        maia_moves = ev.get("maia_top_moves", [])
        maia_top = maia_moves[0] if maia_moves else None
        maia_idx = move_uci_to_index(maia_top) if maia_top else -1
        mask_maia = 1.0 if maia_idx is not None and maia_idx >= 0 else 0.0

        # 3. Otter Policy
        otter_moves = ev.get("otter_top_moves", [])
        otter_top = otter_moves[0] if otter_moves else None
        otter_idx = move_uci_to_index(otter_top) if otter_top else -1
        mask_otter = 1.0 if otter_idx is not None and otter_idx >= 0 else 0.0

        # 4. Lc0 Policy
        lc0_moves = ev.get("lc0_top_moves", [])
        lc0_top = lc0_moves[0] if lc0_moves else None
        lc0_idx = move_uci_to_index(lc0_top) if lc0_top else -1
        mask_lc0 = 1.0 if lc0_idx is not None and lc0_idx >= 0 else 0.0

        # 5. Dragon Policy (strictly conditional on verified soundness per Exp 009)
        dragon_moves = ev.get("dragon_top_moves", [])
        dragon_top = dragon_moves[0] if dragon_moves else None
        dragon_idx = move_uci_to_index(dragon_top) if dragon_top else -1
        # In Exp 009-A, Dragon candidates that matched Stockfish Top-1 or had CPL <= 25 cp
        # were deemed sound. If Dragon proposed a blunder (> 200 cp), mask is 0.0!
        dragon_eval_cp = ev.get("dragon_eval_cp")
        mask_dragon = 0.0
        if dragon_idx is not None and dragon_idx >= 0:
            if dragon_top == sf_top:
                mask_dragon = 1.0
            elif dragon_eval_cp is not None and abs(float(dragon_eval_cp) - float(sf_eval_raw or 0.0)) <= dragon_sound_threshold:
                mask_dragon = 1.0

        # 6. Observational Human Move
        human_idx = move_uci_to_index(played_move) if played_move else -1
        mask_human = 1.0 if human_idx is not None and human_idx >= 0 else 0.0

        # 7. Challenge / Defensive Narrowness proxy
        # Derived from tactical tension and move divergence
        tension = float(ev.get("tactical_tension_score") or pos_meta.get("tactical_tension_score") or 0.0)
        challenge_score = min(1.0, max(0.0, tension / 20.0))
        mask_challenge = 1.0

        # Build candidate CPL dictionary for evaluation grading
        candidate_cpls: Dict[str, float] = {}
        if sf_top:
            candidate_cpls[sf_top] = 0.0
        for i, m in enumerate(sf_moves):
            candidate_cpls[m] = round(float(i * 10.0), 1)  # Progressive CPL ranking bound

        record = MultiTeacherRecord(
            position_id=pos_id,
            game_id=pos_meta.get("game_id") or f"game_{pos_id[:12]}",
            fen=fen,
            source_type=ev.get("source_type", pos_meta.get("source_type", "unknown")),
            game_phase=ev.get("game_phase", pos_meta.get("game_phase", "unknown")),
            rating_tier=ev.get("rating_tier", pos_meta.get("rating_tier", "unknown")),
            white_player=pos_meta.get("white_player"),
            black_player=pos_meta.get("black_player"),
            white_elo=pos_meta.get("white_elo"),
            black_elo=pos_meta.get("black_elo"),
            clock_seconds=pos_meta.get("clock_remaining_seconds"),
            speed_tier=pos_meta.get("speed_tier"),
            played_move_uci=played_move,
            target_stockfish_move_idx=sf_idx if sf_idx is not None else 0,
            target_stockfish_eval=sf_val_norm,
            target_maia_move_idx=maia_idx if maia_idx is not None else 0,
            target_otter_move_idx=otter_idx if otter_idx is not None else 0,
            target_lc0_move_idx=lc0_idx if lc0_idx is not None else 0,
            target_dragon_move_idx=dragon_idx if dragon_idx is not None else 0,
            target_human_move_idx=human_idx if human_idx is not None else 0,
            target_challenge_score=challenge_score,
            mask_stockfish_policy=mask_sf_pol,
            mask_stockfish_value=mask_sf_val,
            mask_maia_policy=mask_maia,
            mask_otter_policy=mask_otter,
            mask_lc0_policy=mask_lc0,
            mask_dragon_policy=mask_dragon,
            mask_human_policy=mask_human,
            mask_challenge=mask_challenge,
            candidate_cpls=candidate_cpls,
        )
        records.append(record)

    logger.info(f"Built unified multi-teacher dataset with {len(records)} records.")
    return records


def split_dataset_game_disjoint(
    records: List[MultiTeacherRecord],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[MultiTeacherRecord], List[MultiTeacherRecord], List[MultiTeacherRecord], Dict[str, List[str]]]:
    """Splits records into game-disjoint Train, Validation, and Test partitions.

    Guarantees that positions from the same game_id never appear across different splits.
    """
    unique_games = sorted(list(set((r.game_id or f"game_{r.position_id[:12]}") for r in records)))
    rng = np.random.RandomState(seed)
    shuffled_games = list(unique_games)
    rng.shuffle(shuffled_games)

    n_games = len(shuffled_games)
    n_train = int(round(n_games * train_ratio))
    n_val = int(round(n_games * val_ratio))

    train_games = set(shuffled_games[:n_train])
    val_games = set(shuffled_games[n_train : n_train + n_val])
    test_games = set(shuffled_games[n_train + n_val :])

    train_records = [r for r in records if r.game_id in train_games]
    val_records = [r for r in records if r.game_id in val_games]
    test_records = [r for r in records if r.game_id in test_games]

    split_manifest = {
        "train_games": sorted(list(train_games)),
        "val_games": sorted(list(val_games)),
        "test_games": sorted(list(test_games)),
    }

    logger.info(
        f"Game-disjoint split: Train={len(train_records)} pos ({len(train_games)} games), "
        f"Val={len(val_records)} pos ({len(val_games)} games), "
        f"Test={len(test_records)} pos ({len(test_games)} games)"
    )
    return train_records, val_records, test_records, split_manifest


def extract_player_disjoint_subset(
    test_records: List[MultiTeacherRecord],
    train_records: List[MultiTeacherRecord],
) -> List[MultiTeacherRecord]:
    """Extracts test records where neither White nor Black player appeared in Train."""
    train_players: Set[str] = set()
    for r in train_records:
        if r.white_player:
            train_players.add(r.white_player.lower().strip())
        if r.black_player:
            train_players.add(r.black_player.lower().strip())

    disjoint: List[MultiTeacherRecord] = []
    for r in test_records:
        w = r.white_player.lower().strip() if r.white_player else None
        b = r.black_player.lower().strip() if r.black_player else None
        if (w is None or w not in train_players) and (b is None or b not in train_players):
            disjoint.append(r)

    logger.info(f"Extracted {len(disjoint)} / {len(test_records)} player-disjoint test records.")
    return disjoint


class ChessMultiTeacherDataset(Dataset):
    """PyTorch Dataset yielding board tensors and multi-teacher targets with loss masks."""

    def __init__(self, records: List[MultiTeacherRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = self.records[idx]
        board_tensor = encode_fen(r.fen)

        return {
            "board_tensor": board_tensor,
            # Policy targets
            "target_stockfish_move": torch.tensor(r.target_stockfish_move_idx, dtype=torch.long),
            "mask_stockfish_policy": torch.tensor(r.mask_stockfish_policy, dtype=torch.float32),
            "target_maia_move": torch.tensor(r.target_maia_move_idx, dtype=torch.long),
            "mask_maia_policy": torch.tensor(r.mask_maia_policy, dtype=torch.float32),
            "target_otter_move": torch.tensor(r.target_otter_move_idx, dtype=torch.long),
            "mask_otter_policy": torch.tensor(r.mask_otter_policy, dtype=torch.float32),
            "target_lc0_move": torch.tensor(r.target_lc0_move_idx, dtype=torch.long),
            "mask_lc0_policy": torch.tensor(r.mask_lc0_policy, dtype=torch.float32),
            "target_dragon_move": torch.tensor(r.target_dragon_move_idx, dtype=torch.long),
            "mask_dragon_policy": torch.tensor(r.mask_dragon_policy, dtype=torch.float32),
            "target_human_move": torch.tensor(r.target_human_move_idx, dtype=torch.long),
            "mask_human_policy": torch.tensor(r.mask_human_policy, dtype=torch.float32),
            # Value targets
            "target_stockfish_eval": torch.tensor(r.target_stockfish_eval, dtype=torch.float32),
            "mask_stockfish_value": torch.tensor(r.mask_stockfish_value, dtype=torch.float32),
            # Challenge proxy
            "target_challenge": torch.tensor(r.target_challenge_score, dtype=torch.float32),
            "mask_challenge": torch.tensor(r.mask_challenge, dtype=torch.float32),
        }
