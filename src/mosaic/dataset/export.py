"""Atomic dataset export utilities."""

import json
from pathlib import Path
import tempfile
from typing import Any, Dict, List
from mosaic.utils.logging import get_logger

logger = get_logger("dataset.export")


class DatasetExporter:
    """Exports validated MOSAIC examples with atomic file write safety."""

    @staticmethod
    def export_jsonl(examples: List[Dict[str, Any]], output_path: Path) -> Path:
        """Exports examples to a JSONL file atomically."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temporary file first in the same directory for atomic rename
        temp_dir = output_path.parent
        with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding="utf-8") as tf:
            temp_path = Path(tf.name)
            for ex in examples:
                tf.write(json.dumps(ex, default=str) + "\n")

        # Atomic replace
        temp_path.replace(output_path)
        logger.info(f"Successfully exported {len(examples)} examples to {output_path}")
        return output_path

    @staticmethod
    def export_json(example: Dict[str, Any], output_path: Path) -> Path:
        """Exports a single example to a JSON file atomically."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        temp_dir = output_path.parent
        with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding="utf-8") as tf:
            temp_path = Path(tf.name)
            json.dump(example, tf, indent=2, default=str)

        temp_path.replace(output_path)
        return output_path
