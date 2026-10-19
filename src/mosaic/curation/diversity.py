"""Strategic-state clustering, behavioral-value scoring, and diversity filtering.

Implements streaming, hypothesis-neutral diversity selection across continuous
positional feature space (24D) and categorical strategic strata (opening family,
pawn structure archetype, game phase, rating tier, speed tier).
"""

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import numpy as np

from mosaic.curation.features import LightweightStateFeatures


def classify_rating_tier(white_elo: Optional[int], black_elo: Optional[int]) -> str:
    """Classify players into standard competitive Elo rating tiers."""
    elos = [e for e in (white_elo, black_elo) if e is not None and e > 0]
    if not elos:
        return "unknown"
    avg_elo = sum(elos) / len(elos)
    if avg_elo < 1400:
        return "casual"  # < 1400
    elif avg_elo < 1800:
        return "intermediate"  # 1400 - 1799
    elif avg_elo < 2200:
        return "advanced"  # 1800 - 2199
    else:
        return "master"  # 2200+


def classify_speed_tier(time_control: Optional[str]) -> str:
    """Classify Lichess TimeControl header into standard speed regimes."""
    if not time_control or time_control == "-" or "?" in time_control:
        return "unknown"
    try:
        parts = time_control.split("+")
        base_seconds = int(parts[0])
        inc_seconds = int(parts[1]) if len(parts) > 1 else 0
        total_estimate = base_seconds + 40 * inc_seconds

        if total_estimate < 180:
            return "bullet"
        elif total_estimate < 480:
            return "blitz"
        elif total_estimate < 1500:
            return "rapid"
        else:
            return "classical"
    except (ValueError, IndexError):
        return "unknown"


@dataclass(frozen=True)
class StratumKey:
    """Discrete multi-dimensional stratum key for balanced representation."""
    opening_family: str
    pawn_structure: str
    game_phase: str
    rating_tier: str
    speed_tier: str

    def to_string(self) -> str:
        return f"{self.opening_family}|{self.pawn_structure}|{self.game_phase}|{self.rating_tier}|{self.speed_tier}"


@dataclass
class BehavioralValueScore:
    """Component breakdown of the behavioral informational value score."""
    total_score: float  # [0.0, 1.0]
    phase_timing_score: float
    tactical_tension_score: float
    structural_asymmetry_score: float
    decision_richness_score: float
    dynamic_context_score: float
    rationale_tags: List[str] = field(default_factory=list)


class BehavioralValueScorer:
    """Scores a position's informational density for studying human strategic behavior."""

    @staticmethod
    def score(
        features: LightweightStateFeatures,
        board: chess.Board,
        clock_remaining: Optional[float] = None,
    ) -> BehavioralValueScore:
        """Compute multi-factor behavioral value score in [0.0, 1.0]."""
        rationale_tags: List[str] = []

        # 1. Phase & Timing Score (Weight: 0.20)
        # Penalize ultra-early book plies (< 10) unless sharp tactical divergence
        ply = features.ply
        if ply < 10:
            phase_score = 0.2
        elif 10 <= ply < 16:
            phase_score = 0.7  # Transition out of opening
            rationale_tags.append("opening_transition")
        elif 16 <= ply <= 50:
            phase_score = 1.0  # Full middlegame richness
            rationale_tags.append("active_middlegame")
        elif 50 < ply <= 80:
            phase_score = 0.8  # Complex endgame
            rationale_tags.append("complex_endgame")
        else:
            phase_score = 0.5  # Deep endgame

        # 2. Tactical Tension & Concrete Calculation (Weight: 0.25)
        # Positions with captures, checks, or hanging pieces test concrete calculation
        hanging_total = features.hanging_pieces_white + features.hanging_pieces_black
        tactical_raw = (
            features.tactical_tension_score * 0.4
            + hanging_total * 0.8
            + (1.0 if features.is_check else 0.0)
        )
        tactical_score = min(1.0, tactical_raw / 6.0)
        if hanging_total > 0:
            rationale_tags.append("hanging_material")
        if features.tactical_tension_score >= 5:
            rationale_tags.append("high_tactical_tension")
        if features.is_check:
            rationale_tags.append("in_check")

        # 3. Structural & Strategic Asymmetry (Weight: 0.25)
        # Imbalanced pawn structures and material compositions demand planning
        asym_raw = 0.0
        if features.pawn_structure_archetype in {
            "sicilian_structure",
            "french_caro_structure",
            "kings_indian_structure",
            "closed_center_chain",
            "central_tension_dynamic",
            "open_files_fluid",
        }:
            asym_raw += 0.4
            rationale_tags.append(f"structure_{features.pawn_structure_archetype}")
        if features.opposite_colored_bishops:
            asym_raw += 0.3
            rationale_tags.append("opposite_bishops")
        if (features.passed_pawns_white + features.passed_pawns_black) > 0:
            asym_raw += 0.3
            rationale_tags.append("passed_pawns")
        if abs(features.pawn_islands_white - features.pawn_islands_black) > 0:
            asym_raw += 0.2
        if features.material_asymmetry > 0:
            asym_raw += 0.3
            rationale_tags.append("material_asymmetry")
        structural_score = min(1.0, asym_raw)

        # 4. Decision Richness & Space (Weight: 0.20)
        # More legal moves = wider branching factor where human heuristics diverge
        legal = features.legal_moves_count
        if legal <= 3:
            decision_score = 0.1  # Virtually forced move
        elif legal <= 10:
            decision_score = 0.4
        elif legal <= 25:
            decision_score = 0.8
        else:
            decision_score = 1.0  # Rich decision space
            rationale_tags.append("broad_decision_space")

        # 5. Dynamic Context & Clock Pressure (Weight: 0.10)
        king_exp = max(features.king_exposure_white, features.king_exposure_black)
        dynamic_raw = min(1.0, king_exp / 4.0)
        if king_exp >= 3:
            rationale_tags.append("exposed_king")

        if clock_remaining is not None and clock_remaining > 0:
            if clock_remaining < 30.0:
                dynamic_raw = max(dynamic_raw, 1.0)
                rationale_tags.append("extreme_time_pressure")
            elif clock_remaining < 90.0:
                dynamic_raw = max(dynamic_raw, 0.8)
                rationale_tags.append("moderate_time_pressure")
            else:
                dynamic_raw = max(dynamic_raw, 0.5)
        else:
            dynamic_raw = max(dynamic_raw, 0.5)

        dynamic_score = min(1.0, dynamic_raw)

        # Weighted composite score
        total_score = (
            0.20 * phase_score
            + 0.25 * tactical_score
            + 0.25 * structural_score
            + 0.20 * decision_score
            + 0.10 * dynamic_score
        )
        total_score = round(max(0.0, min(1.0, total_score)), 4)

        return BehavioralValueScore(
            total_score=total_score,
            phase_timing_score=round(phase_score, 4),
            tactical_tension_score=round(tactical_score, 4),
            structural_asymmetry_score=round(structural_score, 4),
            decision_richness_score=round(decision_score, 4),
            dynamic_context_score=round(dynamic_score, 4),
            rationale_tags=rationale_tags,
        )


from collections import deque
import collections

from mosaic.utils.hashing import hash_fen


class StrategicDiversityFilter:
    """Online streaming diversity selector and stratum balancer with bounded memory.

    Maintains a 24-dimensional continuous feature reservoir of strictly bounded size
    (default <= 5,000 exemplars) and categorical stratum quotas to maximize coverage
    of the chess strategic space without unbounded memory growth. Also maintains a
    bounded LRU deduplication window (default 100,000 states).
    """

    def __init__(
        self,
        target_positions: int = 1000,
        min_behavioral_score: float = 0.35,
        min_utility_threshold: float = 0.40,
        weight_behavioral: float = 0.45,
        weight_diversity: float = 0.35,
        weight_stratum_rarity: float = 0.20,
        max_per_stratum_ratio: float = 0.08,  # No single stratum > 8% of target
        max_reservoir_size: int = 5000,       # Strict bound on continuous exemplar vectors
        max_dedup_hashes: int = 100000,       # Strict bound on seen state FEN hashes
    ):
        self.target_positions = target_positions
        self.min_behavioral_score = min_behavioral_score
        self.min_utility_threshold = min_utility_threshold
        self.weight_behavioral = weight_behavioral
        self.weight_diversity = weight_diversity
        self.weight_stratum_rarity = weight_stratum_rarity
        self.max_per_stratum = max(5, int(target_positions * max_per_stratum_ratio))
        self.max_reservoir_size = max_reservoir_size
        self.max_dedup_hashes = max_dedup_hashes

        # Continuous feature bank: shape (N <= max_reservoir_size, 24)
        self._retained_vectors: List[np.ndarray] = []
        self._vector_strata: List[str] = []
        self._vectors_matrix: Optional[np.ndarray] = None
        self._vectors_sq_norms: Optional[np.ndarray] = None

        # Categorical stratum tracking
        self.stratum_counts: Dict[str, int] = {}
        self.retained_count: int = 0

        # Bounded FEN deduplication tracking
        self._seen_fen_hashes: Set[str] = set()
        self._seen_fen_fifo: deque = deque()

        # High-level diversity metrics
        self.opening_family_counts: Dict[str, int] = {}
        self.pawn_structure_counts: Dict[str, int] = {}
        self.phase_counts: Dict[str, int] = {}
        self.rating_tier_counts: Dict[str, int] = {}
        self.speed_tier_counts: Dict[str, int] = {}

    def is_duplicate(self, fen: str) -> bool:
        """Check if FEN state has already been seen in the deduplication window."""
        h = hash_fen(fen)
        return h in self._seen_fen_hashes

    def record_seen(self, fen: str) -> None:
        """Record FEN state into the bounded deduplication window."""
        h = hash_fen(fen)
        if h not in self._seen_fen_hashes:
            if len(self._seen_fen_hashes) >= self.max_dedup_hashes:
                oldest = self._seen_fen_fifo.popleft()
                self._seen_fen_hashes.discard(oldest)
            self._seen_fen_hashes.add(h)
            self._seen_fen_fifo.append(h)

    def compute_distance_to_nearest(self, vector: List[float]) -> float:
        """Compute Euclidean distance in 24D space to nearest retained neighbor."""
        if not self._retained_vectors:
            return 1.5  # Prior default when bank is empty

        if self._vectors_matrix is None or len(self._vectors_matrix) != len(self._retained_vectors):
            self._vectors_matrix = np.vstack(self._retained_vectors)
            self._vectors_sq_norms = np.sum(self._vectors_matrix ** 2, axis=1)

        v = np.array(vector, dtype=np.float32)
        v_sq = float(np.dot(v, v))
        # Vectorized Euclidean squared distance via BLAS GEMV: ||x - v||^2 = ||x||^2 - 2(x . v) + ||v||^2
        dists_sq = self._vectors_sq_norms - 2.0 * np.dot(self._vectors_matrix, v) + v_sq
        min_sq = float(np.min(dists_sq))
        return float(np.sqrt(max(0.0, min_sq)))

    def evaluate_candidate(
        self,
        features: LightweightStateFeatures,
        board: chess.Board,
        opening_family: str,
        rating_tier: str,
        speed_tier: str,
        clock_remaining: Optional[float] = None,
        fen: Optional[str] = None,
    ) -> Tuple[bool, float, Dict[str, Any]]:
        """Evaluate candidate position for retention.

        Returns:
            should_retain: bool
            utility_score: float in [0.0, 1.0]
            metadata: dict with scores, stratum key, and rationale
        """
        # Guard 0: Check deduplication window
        candidate_fen = fen or board.fen()
        if self.is_duplicate(candidate_fen):
            return False, 0.0, {
                "decision": "rejected_duplicate_position",
                "behavioral_score": 0.0,
            }

        # 1. Behavioral Value Score
        beh_score_obj = BehavioralValueScorer.score(features, board, clock_remaining)
        beh_score = beh_score_obj.total_score

        # Guard 1: Filter out degenerate / ultra-low information positions early
        if beh_score < self.min_behavioral_score:
            return False, beh_score, {
                "decision": "rejected_low_behavioral_score",
                "behavioral_score": beh_score,
            }

        # 2. Stratum Rarity
        stratum = StratumKey(
            opening_family=opening_family,
            pawn_structure=features.pawn_structure_archetype,
            game_phase=features.game_phase,
            rating_tier=rating_tier,
            speed_tier=speed_tier,
        )
        stratum_str = stratum.to_string()
        current_stratum_count = self.stratum_counts.get(stratum_str, 0)

        # Guard 2: Prevent one stratum from overwhelming the dataset
        if current_stratum_count >= self.max_per_stratum:
            return False, beh_score, {
                "decision": "rejected_stratum_saturated",
                "stratum": stratum_str,
                "current_count": current_stratum_count,
            }

        stratum_rarity = 1.0 / (1.0 + current_stratum_count)

        # 3. Continuous 24D Distance / Novelty Score
        vec = features.to_vector()
        dist_nearest = self.compute_distance_to_nearest(vec)
        # Normalize: in [0, 1]^24 space, dist typically 0.2 to 2.0; map to [0, 1]
        div_score = min(1.0, dist_nearest / 1.5)

        # 4. Composite Retention Utility
        utility = (
            self.weight_behavioral * beh_score
            + self.weight_diversity * div_score
            + self.weight_stratum_rarity * stratum_rarity
        )
        utility = round(utility, 4)

        # Check threshold
        should_retain = utility >= self.min_utility_threshold

        rationale_tags = list(beh_score_obj.rationale_tags)
        if div_score > 0.6:
            rationale_tags.append("high_spatial_novelty")
        if stratum_rarity >= 0.9:
            rationale_tags.append("novel_stratum")

        metadata = {
            "decision": "retained" if should_retain else "rejected_below_threshold",
            "composite_utility": utility,
            "behavioral_score": beh_score,
            "diversity_score": round(div_score, 4),
            "stratum_rarity": round(stratum_rarity, 4),
            "nearest_neighbor_distance": round(dist_nearest, 4),
            "stratum": stratum_str,
            "rationale_tags": rationale_tags,
            "rationale_summary": ", ".join(rationale_tags) if rationale_tags else "standard_coverage",
        }

        return should_retain, utility, metadata

    def commit_retained(
        self,
        features: LightweightStateFeatures,
        opening_family: str,
        rating_tier: str,
        speed_tier: str,
        fen: Optional[str] = None,
    ) -> None:
        """Register retained position vector and update diversity statistics with bounded memory."""
        stratum = StratumKey(
            opening_family=opening_family,
            pawn_structure=features.pawn_structure_archetype,
            game_phase=features.game_phase,
            rating_tier=rating_tier,
            speed_tier=speed_tier,
        )
        stratum_str = stratum.to_string()

        # Bounded FEN deduplication
        if fen:
            self.record_seen(fen)

        vec = np.array(features.to_vector(), dtype=np.float32)

        # Bounded Exemplar Reservoir replacement
        if len(self._retained_vectors) < self.max_reservoir_size:
            self._retained_vectors.append(vec)
            self._vector_strata.append(stratum_str)
        else:
            # Replace exemplar from the most saturated stratum to preserve spatial dispersion (O(N) single-pass)
            replace_idx = max(
                range(len(self._vector_strata)),
                key=lambda i: self.stratum_counts.get(self._vector_strata[i], 0),
            )
            self._retained_vectors[replace_idx] = vec
            self._vector_strata[replace_idx] = stratum_str

        self._vectors_matrix = None  # Invalidate cached matrix
        self._vectors_sq_norms = None

        self.stratum_counts[stratum_str] = self.stratum_counts.get(stratum_str, 0) + 1
        self.retained_count += 1

        # High-level margin updates
        self.opening_family_counts[opening_family] = self.opening_family_counts.get(opening_family, 0) + 1
        self.pawn_structure_counts[features.pawn_structure_archetype] = (
            self.pawn_structure_counts.get(features.pawn_structure_archetype, 0) + 1
        )
        self.phase_counts[features.game_phase] = self.phase_counts.get(features.game_phase, 0) + 1
        self.rating_tier_counts[rating_tier] = self.rating_tier_counts.get(rating_tier, 0) + 1
        self.speed_tier_counts[speed_tier] = self.speed_tier_counts.get(speed_tier, 0) + 1

    def get_diversity_summary(self) -> Dict[str, Any]:
        """Compute summary statistics across all retained dimensions."""
        if not self._retained_vectors:
            return {"retained_count": 0}

        mat = np.vstack(self._retained_vectors)
        centroid = np.mean(mat, axis=0)
        variance = float(np.mean(np.var(mat, axis=0)))
        spread = float(np.mean(np.linalg.norm(mat - centroid, axis=1)))

        return {
            "retained_count": self.retained_count,
            "reservoir_exemplars_count": len(self._retained_vectors),
            "max_reservoir_size": self.max_reservoir_size,
            "dedup_hashes_tracked": len(self._seen_fen_hashes),
            "unique_strata_count": len(self.stratum_counts),
            "mean_feature_variance": round(variance, 6),
            "mean_spread_from_centroid": round(spread, 4),
            "opening_family_distribution": dict(sorted(self.opening_family_counts.items(), key=lambda x: -x[1])),
            "pawn_structure_distribution": dict(sorted(self.pawn_structure_counts.items(), key=lambda x: -x[1])),
            "game_phase_distribution": dict(sorted(self.phase_counts.items(), key=lambda x: -x[1])),
            "rating_tier_distribution": dict(sorted(self.rating_tier_counts.items(), key=lambda x: -x[1])),
            "speed_tier_distribution": dict(sorted(self.speed_tier_counts.items(), key=lambda x: -x[1])),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize filter state for persistent, crash-safe checkpointing."""
        return {
            "target_positions": self.target_positions,
            "min_behavioral_score": self.min_behavioral_score,
            "min_utility_threshold": self.min_utility_threshold,
            "weight_behavioral": self.weight_behavioral,
            "weight_diversity": self.weight_diversity,
            "weight_stratum_rarity": self.weight_stratum_rarity,
            "max_per_stratum": self.max_per_stratum,
            "max_reservoir_size": self.max_reservoir_size,
            "max_dedup_hashes": self.max_dedup_hashes,
            "retained_count": self.retained_count,
            "stratum_counts": dict(self.stratum_counts),
            "opening_family_counts": dict(self.opening_family_counts),
            "pawn_structure_counts": dict(self.pawn_structure_counts),
            "phase_counts": dict(self.phase_counts),
            "rating_tier_counts": dict(self.rating_tier_counts),
            "speed_tier_counts": dict(self.speed_tier_counts),
            "retained_vectors": [v.tolist() for v in self._retained_vectors],
            "vector_strata": list(self._vector_strata),
            "seen_fen_hashes": list(self._seen_fen_hashes),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StrategicDiversityFilter":
        """Reconstruct filter state from checkpoint dictionary."""
        f = cls(
            target_positions=data.get("target_positions", 1000),
            min_behavioral_score=data.get("min_behavioral_score", 0.35),
            min_utility_threshold=data.get("min_utility_threshold", 0.40),
            weight_behavioral=data.get("weight_behavioral", 0.45),
            weight_diversity=data.get("weight_diversity", 0.35),
            weight_stratum_rarity=data.get("weight_stratum_rarity", 0.20),
            max_reservoir_size=data.get("max_reservoir_size", 5000),
            max_dedup_hashes=data.get("max_dedup_hashes", 100000),
        )
        f.max_per_stratum = data.get("max_per_stratum", f.max_per_stratum)
        f.retained_count = data.get("retained_count", 0)
        f.stratum_counts = dict(data.get("stratum_counts", {}))
        f.opening_family_counts = dict(data.get("opening_family_counts", {}))
        f.pawn_structure_counts = dict(data.get("pawn_structure_counts", {}))
        f.phase_counts = dict(data.get("phase_counts", {}))
        f.rating_tier_counts = dict(data.get("rating_tier_counts", {}))
        f.speed_tier_counts = dict(data.get("speed_tier_counts", {}))
        f._retained_vectors = [np.array(v, dtype=np.float32) for v in data.get("retained_vectors", [])]
        f._vector_strata = list(data.get("vector_strata", []))
        seen_hashes = data.get("seen_fen_hashes", [])
        f._seen_fen_hashes = set(seen_hashes)
        f._seen_fen_fifo = deque(seen_hashes)
        return f
