"""PGN ingestion pipeline."""

from pathlib import Path
from typing import Iterator, List, Optional
from mosaic.board.parser import PGNParser, ParsedGame
from mosaic.utils.logging import get_logger

logger = get_logger("dataset.ingest")


class DatasetIngester:
    """Ingests raw PGN files into parsed structured games."""

    def __init__(self, raw_pgn_dir: Path, min_elo: Optional[int] = None) -> None:
        self.raw_pgn_dir = Path(raw_pgn_dir)
        self.parser = PGNParser(default_min_elo=min_elo)

    def ingest_all(self) -> Iterator[ParsedGame]:
        """Ingests all PGN files located in raw_pgn_dir."""
        pgn_files = list(self.raw_pgn_dir.glob("*.pgn"))
        logger.info(f"Discovered {len(pgn_files)} PGN file(s) in {self.raw_pgn_dir}")

        for file_path in pgn_files:
            for game in self.parser.parse_file(file_path):
                yield game

    def ingest_file(self, pgn_path: Path) -> List[ParsedGame]:
        """Ingests a specific PGN file."""
        return list(self.parser.parse_file(pgn_path))
