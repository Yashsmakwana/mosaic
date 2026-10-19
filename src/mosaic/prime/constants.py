"""MOSAIC Prime Global Constants & Unified Score Conventions.

Provides a single authoritative source of truth for all search, evaluation,
transposition table, quiescence, and budgeting thresholds.
"""

# Mate score conventions
MATE_SCORE: float = 100_000.0
MATE_THRESHOLD: float = 90_000.0  # Scores >= MATE_THRESHOLD indicate forced mate
MAX_PLY: int = 64
DRAW_SCORE: float = 0.0

# Soundness and error classification thresholds (centipawns)
STRICT_SOUND_THRESHOLD_CP: float = 15.0
SOUND_THRESHOLD_CP: float = 35.0
INACCURACY_THRESHOLD_CP: float = 50.0
MISTAKE_THRESHOLD_CP: float = 100.0
SEVERE_BLUNDER_THRESHOLD_CP: float = 300.0

# Default computation budgets (milliseconds)
DEFAULT_MIN_BUDGET_MS: float = 1000.0
DEFAULT_MAX_BUDGET_MS: float = 10000.0
DEFAULT_EMERGENCY_BUDGET_MS: float = 200.0

# Candidate generation defaults
DEFAULT_MIN_K: int = 8
DEFAULT_K: int = 12
DEFAULT_MAX_K: int = 16
ALL_MOVES_THRESHOLD: int = 12  # Exhaustively explore all moves if total legal <= threshold
