"""Anti-leakage feature pipeline and game-disjoint partitioning for MoE routing."""

from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from mosaic.counterfactual.splitting import deterministic_game_split
from mosaic.routing.dataset_preparer import PositionRoutingRecord
from mosaic.utils.logging import get_logger

logger = get_logger("routing.features")

# Fields strictly forbidden from entering routing models to prevent target leakage
FORBIDDEN_ROUTING_FIELDS: Set[str] = {
    "played_move_uci",
    "played_move_san",
    "stockfish_top_moves",
    "lc0_top_moves",
    "maia_top_moves",
    "otter_top_moves",
    "dragon_top_moves",
    "specialist_moves",
    "move_cpl",
    "expert_usefulness",
    "actual_response_cpl",
    "actual_opponent_reply",
    "human_defensive_gap",
    "is_observed_human_move",
}

FEATURE_DIM: int = 30


class RoutingFeatureExtractor:
    """Extracts strictly non-leaking, normalized position-derived features for routing."""

    def __init__(self):
        self.is_fitted: bool = False
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def validate_anti_leakage(self, data: Dict[str, Any]) -> None:
        """Asserts that no forbidden outcome or specialist fields are present."""
        for field in FORBIDDEN_ROUTING_FIELDS:
            if field in data and data[field] is not None:
                raise AssertionError(
                    f"CRITICAL LEAKAGE: Forbidden field '{field}' detected in routing feature inputs!"
                )

    def extract_from_record(self, record: PositionRoutingRecord) -> List[float]:
        """Extracts normalized 30D feature vector from a PositionRoutingRecord."""
        # 1. 24D lightweight structural features
        vec_24 = list(record.feature_vector)
        if len(vec_24) < 24:
            vec_24 = vec_24 + [0.0] * (24 - len(vec_24))
        vec_24 = vec_24[:24]

        # 2. Inexpensive position-derived metadata
        meta = record.raw_metadata or {}
        ply = float(meta.get("ply") or 0)
        legal_moves = float(meta.get("legal_moves_count") or 30)
        tension = float(meta.get("tactical_tension_score") or 0)

        ply_scaled = min(1.0, ply / 80.0)
        legal_moves_scaled = min(1.0, legal_moves / 60.0)
        tension_scaled = min(1.0, tension / 20.0)

        # 3. Contextual game metadata (clock, speed, rating)
        clock_sec = record.clock_remaining_seconds if record.clock_remaining_seconds is not None else 180.0
        clock_scaled = min(1.0, max(0.0, float(clock_sec) / 300.0))

        is_fast_tc = 1.0 if record.speed_tier in ("blitz", "bullet") else 0.0

        avg_elo = 1500.0
        if record.white_elo and record.black_elo:
            avg_elo = (float(record.white_elo) + float(record.black_elo)) / 2.0
        elif record.white_elo:
            avg_elo = float(record.white_elo)
        elif record.black_elo:
            avg_elo = float(record.black_elo)
        rating_scaled = min(1.0, max(0.0, (avg_elo - 1000.0) / 1500.0))

        extended_vec = vec_24 + [
            ply_scaled,
            legal_moves_scaled,
            tension_scaled,
            clock_scaled,
            is_fast_tc,
            rating_scaled,
        ]
        return extended_vec

    def extract_features_dict(
        self, data: Dict[str, Any], validate_anti_leakage: bool = True
    ) -> List[float]:
        """Extracts features from an arbitrary dict with optional leakage validation."""
        if validate_anti_leakage:
            self.validate_anti_leakage(data)

        vec_24 = list(data.get("feature_vector_24d", [0.0] * 24) or [0.0] * 24)
        if len(vec_24) < 24:
            vec_24 = vec_24 + [0.0] * (24 - len(vec_24))
        vec_24 = vec_24[:24]

        ply = float(data.get("ply") or 0)
        legal_moves = float(data.get("legal_moves_count") or 30)
        tension = float(data.get("tactical_tension_score") or 0)

        ply_scaled = min(1.0, ply / 80.0)
        legal_moves_scaled = min(1.0, legal_moves / 60.0)
        tension_scaled = min(1.0, tension / 20.0)

        clock_sec = data.get("clock_remaining_seconds")
        clock_sec = float(clock_sec) if clock_sec is not None else 180.0
        clock_scaled = min(1.0, max(0.0, clock_sec / 300.0))

        is_fast_tc = 1.0 if data.get("speed_tier") in ("blitz", "bullet") else 0.0

        white_elo = data.get("white_elo")
        black_elo = data.get("black_elo")
        avg_elo = 1500.0
        if white_elo and black_elo:
            avg_elo = (float(white_elo) + float(black_elo)) / 2.0
        elif white_elo:
            avg_elo = float(white_elo)
        elif black_elo:
            avg_elo = float(black_elo)
        rating_scaled = min(1.0, max(0.0, (avg_elo - 1000.0) / 1500.0))

        return vec_24 + [
            ply_scaled,
            legal_moves_scaled,
            tension_scaled,
            clock_scaled,
            is_fast_tc,
            rating_scaled,
        ]

    def fit(self, X: np.ndarray) -> "RoutingFeatureExtractor":
        """Fits standardization parameters on training features."""
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        # Avoid division by zero on constant features
        self.scale_[self.scale_ == 0.0] = 1.0
        self.is_fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardizes features using fitted mean and scale."""
        if not self.is_fitted or self.mean_ is None or self.scale_ is None:
            return X
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def split_routing_dataset(
    records: List[PositionRoutingRecord],
    seed: int = 42,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
) -> Tuple[List[PositionRoutingRecord], List[PositionRoutingRecord], List[PositionRoutingRecord]]:
    """Splits records into disjoint sets based on unique game_id.

    Guarantees 0% game overlap between train, val, and test splits.
    """
    game_ids = list(set(r.game_id for r in records))
    train_games, val_games, test_games = deterministic_game_split(
        game_ids, seed=seed, train_ratio=train_ratio, val_ratio=val_ratio, test_ratio=test_ratio
    )

    train_set = set(train_games)
    val_set = set(val_games)
    test_set = set(test_games)

    train_records = [r for r in records if r.game_id in train_set]
    val_records = [r for r in records if r.game_id in val_set]
    test_records = [r for r in records if r.game_id in test_set]

    logger.info(
        f"Partitioned {len(records)} records ({len(game_ids)} games): "
        f"Train={len(train_records)} ({len(train_set)} games), "
        f"Val={len(val_records)} ({len(val_set)} games), "
        f"Test={len(test_records)} ({len(test_set)} games)."
    )

    return train_records, val_records, test_records
