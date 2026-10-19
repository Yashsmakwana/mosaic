"""Opening reference state curator for MOSAIC Experiment 008.

Extracts canonical theoretical opening states from Assets/chess-openings-master.zip
and maps them into the UnifiedCuratedState schema (source_type="opening_reference").
"""

import io
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import zipfile

import chess
import chess.pgn

from mosaic.curation.features import LightweightStateFeatureExtractor
from mosaic.curation.openings import extract_opening_family
from mosaic.curation.schema import UnifiedCuratedState
from mosaic.utils.hashing import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("curation.opening_reference")


class OpeningReferenceCurator:
    """Extracts canonical opening reference states from chess-openings TSV database."""

    def __init__(self, zip_path: Optional[Path] = None) -> None:
        if zip_path is None:
            zip_path = Path("Assets") / "chess-openings-master.zip"
        self.zip_path = Path(zip_path)
        self.feature_extractor = LightweightStateFeatureExtractor()

    def curate_all(self, max_records: Optional[int] = None) -> List[UnifiedCuratedState]:
        """Extract canonical opening states from all TSVs in the archive."""
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Opening archive not found: {self.zip_path}")

        records: List[UnifiedCuratedState] = []
        seen_fens = set()
        tsv_names = [f"chess-openings-master/{c}.tsv" for c in ["a", "b", "c", "d", "e"]]

        with zipfile.ZipFile(self.zip_path, "r") as z:
            for tsv_name in tsv_names:
                if tsv_name not in z.namelist():
                    continue

                with z.open(tsv_name) as f:
                    text_io = io.TextIOWrapper(f, encoding="utf-8", errors="replace")
                    header = text_io.readline()  # eco\tname\tpgn

                    for line in text_io:
                        parts = line.strip().split("\t")
                        if len(parts) < 3:
                            continue
                        eco, name, pgn_str = parts[0], parts[1], parts[2]

                        # Parse PGN moves
                        game = chess.pgn.read_game(io.StringIO(pgn_str))
                        if not game:
                            continue

                        board = game.board()
                        moves_uci = []
                        moves_san = []
                        for move in game.mainline_moves():
                            moves_san.append(board.san(move))
                            moves_uci.append(move.uci())
                            board.push(move)

                        fen = board.fen()
                        if fen in seen_fens:
                            continue
                        seen_fens.add(fen)

                        ply_depth = len(moves_uci)
                        last_move_uci = moves_uci[-1] if moves_uci else None
                        last_move_san = moves_san[-1] if moves_san else None
                        turn_str = "white" if board.turn == chess.WHITE else "black"
                        family = extract_opening_family(name)

                        # Compute 24D features
                        features = self.feature_extractor.extract(board)

                        stratum_key = f"{family}|{features.pawn_structure_archetype}|opening|reference|standard"
                        pos_id = generate_id("pos_008_op", fen)

                        record = UnifiedCuratedState(
                            position_id=pos_id,
                            source_type="opening_reference",
                            source_id=f"{eco}:{name}",
                            fen=fen,
                            turn=turn_str,
                            game_id=None,
                            site_url=None,
                            ply=ply_depth,
                            move_number=(ply_depth // 2) + 1,
                            played_move_uci=last_move_uci,
                            played_move_san=last_move_san,
                            move_history=moves_san,
                            result=None,
                            white_player=None,
                            black_player=None,
                            white_elo=None,
                            black_elo=None,
                            avg_elo=None,
                            rating_tier="reference",
                            time_control=None,
                            speed_tier="standard",
                            clock_remaining_seconds=None,
                            eco=eco,
                            opening_name=name,
                            opening_family=family,
                            book_depth_ply=ply_depth,
                            pawn_structure_archetype=features.pawn_structure_archetype,
                            game_phase="opening",
                            legal_moves_count=features.legal_moves_count,
                            is_check=features.is_check,
                            tactical_tension_score=features.tactical_tension_score,
                            hanging_pieces_count=features.hanging_pieces_white + features.hanging_pieces_black,
                            material_balance=features.material_balance,
                            material_asymmetry=features.material_asymmetry,
                            opposite_colored_bishops=features.opposite_colored_bishops,
                            feature_vector_24d=features.to_vector(),
                            stratum_key=stratum_key,
                            composite_utility=0.85,  # High canonical reference utility
                            source_value_score=1.0,
                            diversity_score=1.0,
                            stratum_rarity=1.0,
                            nearest_neighbor_distance=1.0,
                            retention_rationale="canonical_opening_reference_state",
                            rationale_tags=["opening_reference", "theoretical_canonical", "taxonomy_anchor"],
                            provenance={
                                "source_archive": "chess-openings-master.zip",
                                "source_file": tsv_name,
                                "experiment": "008_multi_source_curation",
                            },
                            opening_metadata={
                                "eco": eco,
                                "name": name,
                                "family": family,
                                "pgn": pgn_str,
                                "canonical_depth": ply_depth,
                            },
                        )
                        records.append(record)

                        if max_records and len(records) >= max_records:
                            return records

        logger.info(f"Extracted {len(records)} canonical opening reference states from {self.zip_path}")
        return records
