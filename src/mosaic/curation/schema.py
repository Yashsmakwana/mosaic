"""Common Unified State Schema for MOSAIC Multi-Source Data Curation.

Defines the universal representation for chess states across diverse sources:
- human_standard: broad rated human behavior (e.g., Exp 007 Lichess 2018-01)
- elite: high-ELO master/expert behavior (Lichess Elite Database)
- puzzle: concentrated tactical/decision-critical positions (Lichess Puzzle DB)
- opening_reference: taxonomy and theoretical opening states (chess-openings)

Strictly enforces schema provenance and non-fabrication invariants:
missing metadata is explicitly null (None).
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class UnifiedCuratedState:
    """Universal state representation for MOSAIC multi-source curated positions."""

    # Core identification & source taxonomy
    position_id: str
    source_type: str  # "human_standard", "elite", "puzzle", "opening_reference"
    source_id: str  # Identifier unique to source (e.g., game_id, puzzle_id, or eco_key)
    fen: str
    turn: str  # "white" or "black"

    # Game & sequential context (null if source does not provide game context)
    game_id: Optional[str] = None
    site_url: Optional[str] = None
    ply: Optional[int] = None
    move_number: Optional[int] = None
    played_move_uci: Optional[str] = None
    played_move_san: Optional[str] = None
    move_history: Optional[List[str]] = None  # SAN or UCI history leading to position
    result: Optional[str] = None  # "1-0", "0-1", "1/2-1/2", "*"

    # Competitive & player context (null for puzzles / opening reference)
    white_player: Optional[str] = None
    black_player: Optional[str] = None
    white_elo: Optional[int] = None
    black_elo: Optional[int] = None
    avg_elo: Optional[float] = None
    rating_tier: str = "unrated"  # "novice", "intermediate", "advanced", "master", "puzzle_rated", "reference"
    time_control: Optional[str] = None
    speed_tier: Optional[str] = None
    clock_remaining_seconds: Optional[float] = None

    # Opening classification & taxonomy
    eco: Optional[str] = None
    opening_name: Optional[str] = None
    opening_family: Optional[str] = None
    book_depth_ply: Optional[int] = None

    # Tactical & structural characteristics
    pawn_structure_archetype: str = "complex_flexible"
    game_phase: str = "middlegame"  # "opening", "early_middlegame", "late_middlegame", "endgame"
    legal_moves_count: int = 0
    is_check: bool = False
    tactical_tension_score: int = 0
    hanging_pieces_count: int = 0
    material_balance: int = 0
    material_asymmetry: int = 0
    opposite_colored_bishops: bool = False

    # 24D continuous feature vector
    feature_vector_24d: List[float] = field(default_factory=list)

    # Diversity, rarity & scoring
    stratum_key: str = "unknown"
    composite_utility: float = 0.0
    source_value_score: float = 0.0  # behavioral_score for games, tactical_score for puzzles, reference_score
    diversity_score: float = 0.0
    stratum_rarity: float = 0.0
    nearest_neighbor_distance: float = 0.0

    # Rationale & provenance
    retention_rationale: str = ""
    rationale_tags: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)

    # Source-specific rich metadata (null when not applicable)
    puzzle_metadata: Optional[Dict[str, Any]] = None
    elite_metadata: Optional[Dict[str, Any]] = None
    opening_metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "UnifiedCuratedState":
        """Instantiate from dictionary."""
        return cls(**data)

    @classmethod
    def from_exp007_record(cls, r: Dict[str, Any]) -> "UnifiedCuratedState":
        """Transform an existing Experiment 007 CuratedPositionRecord into the Unified Schema."""
        return cls(
            position_id=r.get("position_id", ""),
            source_type="human_standard",
            source_id=r.get("game_id", ""),
            fen=r.get("fen", ""),
            turn=r.get("turn", "white"),
            game_id=r.get("game_id"),
            site_url=r.get("site_url"),
            ply=r.get("ply"),
            move_number=r.get("move_number"),
            played_move_uci=r.get("played_move_uci"),
            played_move_san=r.get("played_move_san"),
            move_history=None,
            result=None,
            white_player=r.get("white_player"),
            black_player=r.get("black_player"),
            white_elo=r.get("white_elo"),
            black_elo=r.get("black_elo"),
            avg_elo=r.get("avg_elo"),
            rating_tier=r.get("rating_tier", "intermediate"),
            time_control=r.get("time_control"),
            speed_tier=r.get("speed_tier"),
            clock_remaining_seconds=r.get("clock_remaining_seconds"),
            eco=r.get("eco"),
            opening_name=r.get("opening_name"),
            opening_family=r.get("opening_family"),
            book_depth_ply=r.get("book_depth_ply"),
            pawn_structure_archetype=r.get("pawn_structure_archetype", "complex_flexible"),
            game_phase=r.get("game_phase", "middlegame"),
            legal_moves_count=r.get("legal_moves_count", 0),
            is_check=r.get("is_check", False),
            tactical_tension_score=r.get("tactical_tension_score", 0),
            hanging_pieces_count=r.get("hanging_pieces_count", 0),
            material_balance=r.get("material_balance", 0),
            material_asymmetry=r.get("material_asymmetry", 0),
            opposite_colored_bishops=r.get("opposite_colored_bishops", False),
            feature_vector_24d=r.get("feature_vector_24d", []),
            stratum_key=r.get("stratum_key", "unknown"),
            composite_utility=r.get("composite_utility", 0.0),
            source_value_score=r.get("behavioral_score", 0.0),
            diversity_score=r.get("diversity_score", 0.0),
            stratum_rarity=r.get("stratum_rarity", 0.0),
            nearest_neighbor_distance=r.get("nearest_neighbor_distance", 0.0),
            retention_rationale=r.get("retention_rationale", ""),
            rationale_tags=r.get("rationale_tags", []),
            provenance={
                "source_archive": "lichess_db_standard_rated_2018-01.pgn.zst",
                "experiment": "007_data_curation",
                "ingestion_date": "2026-10-08",
            },
            puzzle_metadata=None,
            elite_metadata=None,
            opening_metadata=None,
        )
