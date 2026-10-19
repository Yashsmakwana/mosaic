"""Opening classification layer using the chess-openings reference database.

Indexes 3,800+ standard ECO opening lines directly from Assets/chess-openings-master.zip
and classifies game move sequences using longest-matching prefix lookups in O(M) time.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import zipfile

import chess
from mosaic.utils.logging import get_logger

logger = get_logger("curation.openings")

DEFAULT_ZIP_PATH = Path(__file__).resolve().parents[3] / "Assets" / "chess-openings-master.zip"


@dataclass(frozen=True)
class OpeningMatch:
    """Classified opening annotation."""
    eco: str
    name: str
    family: str
    ply_depth: int

    @property
    def matched_ply(self) -> int:
        return self.ply_depth


def extract_opening_family(name: str) -> str:
    """Extract broad opening family name from opening title.

    Examples:
        'Sicilian Defense: Najdorf Variation' -> 'Sicilian Defense'
        "Queen's Gambit Declined: Orthodox Defense" -> "Queen's Gambit Declined"
        'Ruy Lopez, Morphy Defense' -> 'Ruy Lopez'
    """
    if not name:
        return "Unknown"
    for delim in [":", ",", " - "]:
        if delim in name:
            return name.split(delim)[0].strip()
    return name.strip()


class OpeningClassifier:
    """High-performance prefix-matching opening classifier."""

    def __init__(self, zip_path: Optional[Path] = None) -> None:
        self.zip_path = Path(zip_path) if zip_path else DEFAULT_ZIP_PATH
        self._trie: Dict[Tuple[str, ...], Tuple[str, str, str]] = {}
        self._max_depth: int = 0
        self._loaded: bool = False

    @classmethod
    def from_zip(cls, zip_path: Path) -> "OpeningClassifier":
        classifier = cls(zip_path)
        classifier.load()
        return classifier

    def __len__(self) -> int:
        if not self._loaded:
            self.load()
        return len(self._trie)

    def load(self) -> None:
        """Parse all TSV files in the chess-openings zip archive into an in-memory prefix map."""
        if self._loaded:
            return

        if not self.zip_path.exists():
            logger.warning(f"Opening archive not found at {self.zip_path}. Using fallback classification.")
            self._loaded = True
            return

        logger.info(f"Loading opening taxonomy from {self.zip_path.name}...")
        count = 0
        with zipfile.ZipFile(self.zip_path, "r") as z:
            for tsv_name in ["a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"]:
                archive_member = f"chess-openings-master/{tsv_name}"
                try:
                    data = z.read(archive_member).decode("utf-8")
                except KeyError:
                    # Try root-level tsv
                    try:
                        data = z.read(tsv_name).decode("utf-8")
                    except KeyError:
                        continue

                lines = data.splitlines()
                for line in lines[1:]:
                    if not line.strip():
                        continue
                    parts = line.split("\t")
                    if len(parts) < 3:
                        continue
                    eco, name, pgn_str = parts[0].strip(), parts[1].strip(), parts[2].strip()
                    family = extract_opening_family(name)

                    # Convert SAN tokens to UCI
                    board = chess.Board()
                    uci_seq: List[str] = []
                    tokens = [
                        tok
                        for tok in pgn_str.split()
                        if not tok.endswith(".") and tok not in ("1-0", "0-1", "1/2-1/2", "*")
                    ]
                    for tok in tokens:
                        try:
                            mv = board.parse_san(tok)
                            uci_seq.append(mv.uci())
                            board.push(mv)
                        except Exception:
                            break

                    if uci_seq:
                        seq_tuple = tuple(uci_seq)
                        self._trie[seq_tuple] = (eco, name, family)
                        if len(seq_tuple) > self._max_depth:
                            self._max_depth = len(seq_tuple)
                        count += 1

        self._loaded = True
        logger.info(f"Loaded {count:,} opening lines into Trie (max theoretical depth: {self._max_depth} plies).")

    def classify(self, move_history_uci: List[str]) -> OpeningMatch:
        """Classify a game's move history by finding the longest matching opening prefix."""
        if not self._loaded:
            self.load()

        if not move_history_uci or not self._trie:
            return OpeningMatch(
                eco="A00",
                name="Unclassified / Irregular",
                family="Irregular",
                ply_depth=0,
            )

        max_check = min(len(move_history_uci), self._max_depth, 32)
        # Search from deepest theoretical book move backwards
        for depth in range(max_check, 0, -1):
            prefix = tuple(move_history_uci[:depth])
            if prefix in self._trie:
                eco, name, family = self._trie[prefix]
                return OpeningMatch(
                    eco=eco,
                    name=name,
                    family=family,
                    ply_depth=depth,
                )

        return OpeningMatch(
            eco="A00",
            name="Unclassified / Irregular",
            family="Irregular",
            ply_depth=0,
        )
