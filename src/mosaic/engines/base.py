"""Abstract base class and data models for chess specialist engines."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EngineEvaluation(BaseModel):
    """Normalized evaluation representation."""

    type: str = Field(description="Evaluation type: 'cp' (centipawns), 'mate', 'win_rate', 'probability'")
    value: float = Field(description="Numeric value, e.g. +35 cp, or mate in 2")
    wdl: Optional[List[float]] = Field(default=None, description="[win, draw, loss] probabilities if provided")


class TopMoveInfo(BaseModel):
    """Information regarding a candidate move examined by the engine."""

    move: str = Field(description="Move in UCI notation (e.g. 'e2e4')")
    score: Any = Field(description="Evaluation or probability score")
    pv: List[str] = Field(default_factory=list, description="Principal variation moves in UCI notation")
    nodes: Optional[int] = None
    probability: Optional[float] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class EngineAnalysisResult(BaseModel):
    """Normalized output from any chess specialist engine.

    All engine adapters must return this standardized model while
    faithfully preserving raw, unaltered engine outputs.
    """

    engine: str = Field(description="Engine identifier: 'stockfish', 'lc0', 'maia', 'otter'")
    engine_version: str = Field(description="Engine version string or synthetic fallback indicator")
    position_fen: str = Field(description="Analyzed board FEN")
    candidate_move: Optional[str] = Field(default=None, description="Primary candidate/best move (UCI)")
    evaluation: EngineEvaluation = Field(description="Normalized primary evaluation")
    depth: Optional[int] = Field(default=None, description="Search depth reached")
    nodes: Optional[int] = Field(default=None, description="Nodes evaluated")
    time_ms: Optional[float] = Field(default=None, description="Time taken in milliseconds")
    principal_variation: List[str] = Field(default_factory=list, description="Top principal variation in UCI")
    top_moves: List[TopMoveInfo] = Field(default_factory=list, description="MultiPV / candidate moves list")
    engine_specific: Dict[str, Any] = Field(
        default_factory=dict,
        description="Preserved engine-specific metrics (e.g. Lc0 WDL/Q, Maia policy distribution, Otter time conditioning)",
    )
    raw_output: Any = Field(description="Original, unaltered engine output")


class ChessEngine(ABC):
    """Abstract base class for all MOSAIC specialist chess engines."""

    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None) -> None:
        self.name = name
        self.config = config or {}
        self.engine_version = self.get_engine_version()

    @abstractmethod
    def is_available(self) -> bool:
        """Returns True if the underlying binary, model file, or API is ready."""
        pass

    @abstractmethod
    def analyze_position(
        self,
        fen: str,
        context: Optional[Dict[str, Any]] = None,
        previous_analyses: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> EngineAnalysisResult:
        """Analyzes a board position.

        Parameters
        ----------
        fen : str
            Board position in FEN format.
        context : Optional[Dict[str, Any]]
            Game context including move_history, clocks, elo.
        previous_analyses : Optional[Dict[str, Any]]
            In sequential permutation mode, structured outputs from prior specialists.
        kwargs : Any
            Overrides for depth, nodes, multipv, timeout, etc.
        """
        pass

    @abstractmethod
    def analyze_move(
        self,
        fen: str,
        move: str,
        context: Optional[Dict[str, Any]] = None,
        previous_analyses: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> EngineAnalysisResult:
        """Analyzes a specific candidate move from the given position."""
        pass

    def get_engine_version(self) -> str:
        """Returns the version string corresponding to this engine."""
        return self.name

    def get_model_identity(self) -> str:
        """Returns a string identifying the model weights or executable version."""
        return "default"

    def get_search_config(self, **kwargs: Any) -> Dict[str, Any]:
        """Returns the search parameters that define this analysis run."""
        return {}

    def get_conditioning(self, context: Optional[Dict[str, Any]] = None, **kwargs: Any) -> Dict[str, Any]:
        """Extracts conditioning inputs relevant to this model's predictions."""
        return {}

    def get_pid(self) -> Optional[int]:
        """Returns the process ID of the running persistent engine subprocess, if any."""
        return None

    def close(self) -> None:
        """Closes any persistent process or releases GPU/CPU memory."""
        pass
