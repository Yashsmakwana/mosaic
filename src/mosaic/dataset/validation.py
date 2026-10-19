"""Schema and integrity validation for MOSAIC dataset examples."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import chess

from mosaic.utils.config import get_project_root
from mosaic.utils.logging import get_logger

logger = get_logger("dataset.validation")


class DatasetValidator:
    """Validates processed MOSAIC examples against strict schema and chess invariants."""

    def __init__(self, schema_path: Optional[Path] = None) -> None:
        root = get_project_root()
        self.schema_path = schema_path or (root / "data/schemas/annotation_schema.json")
        self.schema: Dict[str, Any] = self._load_schema()

    def _load_schema(self) -> Dict[str, Any]:
        if not self.schema_path.exists():
            raise FileNotFoundError(f"Schema not found: {self.schema_path}")
        with open(self.schema_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def validate_example(self, example: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """Performs comprehensive validation of a single dataset record.

        Returns (is_valid, list_of_errors).
        """
        errors: List[str] = []

        # 1. Required top-level fields
        required_fields = self.schema.get("required", [])
        for field in required_fields:
            if field not in example:
                errors.append(f"Missing required field: '{field}'")

        if errors:
            return False, errors

        # 2. Schema version check
        if example.get("schema_version") != "1.0.0":
            errors.append(f"Invalid schema_version: {example.get('schema_version')} (expected '1.0.0')")

        # 3. Chess FEN validity
        fen = example.get("fen", "")
        try:
            board = chess.Board(fen)
        except ValueError as e:
            errors.append(f"Invalid FEN string '{fen}': {e}")
            return False, errors

        # 4. Played move legality
        played_move = example.get("played_move")
        if played_move is not None:
            try:
                move = chess.Move.from_uci(played_move)
                if not board.is_legal(move):
                    errors.append(f"Played move '{played_move}' is illegal in position '{fen}'")
            except ValueError:
                errors.append(f"Played move '{played_move}' is not valid UCI notation")

        # 5. Provenance completeness (No anonymous labels)
        prov = example.get("provenance", {})
        prov_required = ["dataset_version", "engine_versions", "prompt_version", "source_game", "created_at"]
        for p_field in prov_required:
            if p_field not in prov:
                errors.append(f"Missing provenance field: 'provenance.{p_field}'")

        # 6. Meta-evaluation dimensions
        meta_eval = example.get("meta_evaluation", {})
        dims = meta_eval.get("dimensions", {})
        required_dims = [
            "objective_quality",
            "human_plausibility",
            "strategic_interest",
            "tactical_tension",
            "novelty",
            "decision_richness",
            "opponent_difficulty",
            "computational_pressure",
            "game_engagement",
            "coherence",
        ]
        for dim in required_dims:
            if dim not in dims:
                errors.append(f"Missing meta-evaluation dimension: '{dim}'")
            else:
                val = dims[dim]
                if not isinstance(val, (int, float)) or not (0.0 <= val <= 1.0):
                    errors.append(f"Dimension '{dim}' value {val} is outside valid [0.0, 1.0] range")

        # 7. Engine analyses presence
        analyses = example.get("engine_analyses", {})
        if not analyses or not isinstance(analyses, dict):
            errors.append("Engine analyses must be a non-empty dictionary of specialist results")

        is_valid = len(errors) == 0
        return is_valid, errors

    def validate_dataset_file(self, jsonl_path: Path) -> Dict[str, Any]:
        """Validates all records in a JSONL file."""
        if not jsonl_path.exists():
            raise FileNotFoundError(f"File not found: {jsonl_path}")

        total = 0
        valid_count = 0
        all_errors: List[Dict[str, Any]] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                total += 1
                try:
                    record = json.loads(line)
                    is_valid, errs = self.validate_example(record)
                    if is_valid:
                        valid_count += 1
                    else:
                        all_errors.append({"line": line_idx, "position_id": record.get("position_id"), "errors": errs})
                except json.JSONDecodeError as e:
                    all_errors.append({"line": line_idx, "errors": [f"Malformed JSON: {e}"]})

        return {
            "file": str(jsonl_path),
            "total_examples": total,
            "valid_examples": valid_count,
            "failed_examples": len(all_errors),
            "success": len(all_errors) == 0,
            "errors": all_errors,
        }
