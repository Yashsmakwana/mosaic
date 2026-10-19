"""Tactical puzzle curation engine for MOSAIC Experiment 008.

Streams Lichess puzzle records from Assets/lichess_db_puzzle.csv.zst, advances
board through the opponent's setup move to reach the critical tactical decision state,
evaluates tactical complexity and theme diversity, enforces motif quota caps to
prevent trivial pattern flooding, and maps records into UnifiedCuratedState.
"""

from collections import Counter, defaultdict
import csv
import io
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import chess
import zstandard as zstd

from mosaic.curation.features import LightweightStateFeatureExtractor
from mosaic.curation.openings import extract_opening_family
from mosaic.curation.schema import UnifiedCuratedState
from mosaic.utils.hashing import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("curation.puzzle")

DEFAULT_PUZZLE_PATH = Path("Assets") / "lichess_db_puzzle.csv.zst"

# Tactical theme weights for tactical complexity scoring
HIGH_VALUE_THEMES = {
    "defensiveMove": 1.25,
    "quietMove": 1.20,
    "intermezzo": 1.15,
    "zugzwang": 1.15,
    "underPromotion": 1.15,
    "sacrifice": 1.10,
    "deflection": 1.05,
    "interference": 1.05,
    "attraction": 1.05,
    "clearance": 1.05,
    "xRayAttack": 1.05,
    "skewer": 1.0,
    "pin": 1.0,
    "fork": 1.0,
    "discoveredAttack": 1.0,
    "doubleCheck": 1.0,
    "kingsideAttack": 1.0,
    "queensideAttack": 1.0,
}

LOW_VALUE_THEMES = {
    "mateIn1": 0.50,  # Penalize trivial single-move checkmates
    "hangingPiece": 0.70,  # One-move simple captures
}


def classify_puzzle_tier(rating: int) -> str:
    """Classify puzzle into tactical difficulty tier."""
    if rating < 1400:
        return "puzzle_novice"
    elif rating < 1800:
        return "puzzle_intermediate"
    elif rating < 2200:
        return "puzzle_advanced"
    else:
        return "puzzle_master"


class PuzzleCurator:
    """Streams and curates high-information tactical puzzle states."""

    def __init__(
        self,
        puzzle_archive_path: Optional[Path] = None,
        max_per_motif: int = 1500,  # Prevent single theme from flooding dataset
        min_popularity: int = 80,  # Quality filter: Lichess popularity >= 80%
        min_rating: int = 1000,
        max_rating: int = 3000,
    ) -> None:
        self.archive_path = Path(puzzle_archive_path or DEFAULT_PUZZLE_PATH)
        self.max_per_motif = max_per_motif
        self.min_popularity = min_popularity
        self.min_rating = min_rating
        self.max_rating = max_rating
        self.feature_extractor = LightweightStateFeatureExtractor()
        self.theme_counts: Counter = Counter()
        self.stratum_counts: Counter = Counter()

    def _compute_tactical_value(
        self,
        rating: int,
        popularity: int,
        nb_plays: int,
        themes: List[str],
        features_tension: int,
        solution_length: int,
    ) -> Tuple[float, List[str]]:
        """Calculate tactical information density score."""
        # Rating factor (normalized 1000 to 2600)
        norm_rating = min(1.0, max(0.0, (rating - 1000) / 1600.0))
        rating_score = 0.3 + 0.7 * norm_rating

        # Popularity factor
        pop_score = max(0.0, min(1.0, (popularity - 50) / 50.0))

        # Solution depth factor (puzzles with >= 3 plies require deeper calculation)
        depth_score = min(1.0, solution_length / 6.0)

        # Tactical theme multiplier
        multiplier = 1.0
        rationale_tags = []
        for th in themes:
            if th in HIGH_VALUE_THEMES:
                multiplier *= HIGH_VALUE_THEMES[th]
                rationale_tags.append(f"motif:{th}")
            elif th in LOW_VALUE_THEMES:
                multiplier *= LOW_VALUE_THEMES[th]

        # Feature tension bonus
        tension_bonus = min(0.3, features_tension * 0.05)

        tactical_score = round(
            (0.40 * rating_score + 0.30 * pop_score + 0.30 * depth_score + tension_bonus) * multiplier,
            4,
        )
        return tactical_score, rationale_tags

    def stream_and_curate(
        self,
        target_positions: int = 20000,
        max_puzzles_scan: int = 150000,
        batch_id: str = "PUZZLE_BATCH_01",
    ) -> Tuple[List[UnifiedCuratedState], Dict[str, Any]]:
        """Stream puzzle CSV records, curate high-information states, and return records."""
        if not self.archive_path.exists():
            raise FileNotFoundError(f"Puzzle archive not found: {self.archive_path}")

        t0 = time.perf_counter()
        retained: List[UnifiedCuratedState] = []
        scanned_count = 0
        seen_fens: Set[str] = set()

        dctx = zstd.ZstdDecompressor()
        with open(self.archive_path, "rb") as fh:
            with dctx.stream_reader(fh) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
                csv_reader = csv.DictReader(text_stream)

                try:
                    for row in csv_reader:
                        scanned_count += 1
                        if scanned_count > max_puzzles_scan or len(retained) >= target_positions:
                            break

                        try:
                            rating = int(row.get("Rating", 0))
                            popularity = int(row.get("Popularity", 0))
                            nb_plays = int(row.get("NbPlays", 0))
                        except (ValueError, TypeError):
                            continue

                        # Basic quality gates
                        if popularity < self.min_popularity or rating < self.min_rating or rating > self.max_rating:
                            continue
                        if nb_plays < 100:  # Minimum community validation
                            continue

                        moves_str = row.get("Moves", "").strip()
                        if not moves_str:
                            continue
                        moves = moves_str.split()
                        if len(moves) < 2:
                            continue

                        raw_fen = row.get("FEN", "").strip()
                        if not raw_fen:
                            continue

                        # Advance through opponent's setup move to reach the tactical decision state
                        try:
                            board = chess.Board(raw_fen)
                            setup_move = chess.Move.from_uci(moves[0])
                            if setup_move not in board.legal_moves:
                                continue
                            board.push(setup_move)
                        except Exception:
                            continue

                        decision_fen = board.fen()
                        if decision_fen in seen_fens:
                            continue

                        # Tactical solution details
                        try:
                            first_solution_move = chess.Move.from_uci(moves[1])
                            if first_solution_move not in board.legal_moves:
                                continue
                            solution_san = board.san(first_solution_move)
                            solution_uci = moves[1]
                        except Exception:
                            continue

                        # Themes and motif quota filtering
                        themes = row.get("Themes", "").split()
                        primary_motif = themes[0] if themes else "tactical"
                        if self.theme_counts[primary_motif] >= self.max_per_motif:
                            # Skip if this specific motif is already saturated
                            continue

                        # Compute 24D features
                        features = self.feature_extractor.extract(board)

                        # Tactical score
                        tactical_score, rationale_tags = self._compute_tactical_value(
                            rating=rating,
                            popularity=popularity,
                            nb_plays=nb_plays,
                            themes=themes,
                            features_tension=features.tactical_tension_score,
                            solution_length=len(moves) - 1,
                        )

                        if tactical_score < 0.40:
                            continue

                        # Stratum key
                        puzzle_tier = classify_puzzle_tier(rating)
                        opening_tag = row.get("OpeningTags", "").strip().split()[0] if row.get("OpeningTags") else "Unknown"
                        opening_family = extract_opening_family(opening_tag.replace("_", " "))
                        stratum_key = f"{opening_family}|{features.pawn_structure_archetype}|{features.game_phase}|{puzzle_tier}|{primary_motif}"

                        if self.stratum_counts[stratum_key] >= 40:
                            continue

                        # Retain position
                        seen_fens.add(decision_fen)
                        self.theme_counts[primary_motif] += 1
                        self.stratum_counts[stratum_key] += 1

                        puzzle_id = row.get("PuzzleId", "")
                        game_url = row.get("GameUrl", "")
                        game_id = None
                        if game_url:
                            # Extract game_id from https://lichess.org/XYZ123/black#48
                            m = re.search(r"lichess\.org/([a-zA-Z0-9]+)", game_url)
                            if m:
                                game_id = m.group(1)

                        turn_str = "white" if board.turn == chess.WHITE else "black"
                        pos_id = generate_id("pos_008_pz", decision_fen)

                        record = UnifiedCuratedState(
                            position_id=pos_id,
                            source_type="puzzle",
                            source_id=puzzle_id,
                            fen=decision_fen,
                            turn=turn_str,
                            game_id=game_id,
                            site_url=game_url if game_url else None,
                            ply=None,
                            move_number=None,
                            played_move_uci=solution_uci,
                            played_move_san=solution_san,
                            move_history=None,
                            result=None,
                            white_player=None,
                            black_player=None,
                            white_elo=None,
                            black_elo=None,
                            avg_elo=float(rating),
                            rating_tier=puzzle_tier,
                            time_control=None,
                            speed_tier=None,
                            clock_remaining_seconds=None,
                            eco=None,
                            opening_name=opening_tag.replace("_", " ") if opening_tag != "Unknown" else None,
                            opening_family=opening_family,
                            book_depth_ply=None,
                            pawn_structure_archetype=features.pawn_structure_archetype,
                            game_phase=features.game_phase,
                            legal_moves_count=features.legal_moves_count,
                            is_check=features.is_check,
                            tactical_tension_score=features.tactical_tension_score,
                            hanging_pieces_count=features.hanging_pieces_white + features.hanging_pieces_black,
                            material_balance=features.material_balance,
                            material_asymmetry=features.material_asymmetry,
                            opposite_colored_bishops=features.opposite_colored_bishops,
                            feature_vector_24d=features.to_vector(),
                            stratum_key=stratum_key,
                            composite_utility=tactical_score,
                            source_value_score=tactical_score,
                            diversity_score=1.0,
                            stratum_rarity=1.0 / (1.0 + self.stratum_counts[stratum_key]),
                            nearest_neighbor_distance=1.0,
                            retention_rationale=f"tactical_decision_state: {', '.join(themes[:3])}",
                            rationale_tags=["puzzle_tactical", puzzle_tier] + rationale_tags[:4],
                            provenance={
                                "source_archive": "lichess_db_puzzle.csv.zst",
                                "puzzle_id": puzzle_id,
                                "batch_id": batch_id,
                                "experiment": "008_multi_source_curation",
                            },
                            puzzle_metadata={
                                "puzzle_id": puzzle_id,
                                "rating": rating,
                                "rating_deviation": int(row.get("RatingDeviation", 0)),
                                "popularity": popularity,
                                "nb_plays": nb_plays,
                                "themes": themes,
                                "solution_moves": moves[1:],
                                "game_url": game_url,
                                "opening_tags": row.get("OpeningTags"),
                            },
                            elite_metadata=None,
                            opening_metadata=None,
                        )
                        retained.append(record)

                        if scanned_count % 10000 == 0:
                            logger.info(
                                f"Puzzle progress: {scanned_count:,} scanned, "
                                f"{len(retained):,} retained across {len(self.stratum_counts):,} strata"
                            )

                except zstd.ZstdError as ze:
                    logger.warning(f"Handled zstd frame limit gracefully at line {scanned_count:,}: {ze}")

        elapsed = time.perf_counter() - t0
        stats = {
            "batch_id": batch_id,
            "scanned": scanned_count,
            "retained": len(retained),
            "elapsed_seconds": round(elapsed, 2),
            "rate_scanned": round(scanned_count / max(0.01, elapsed), 1),
            "rate_curated": round(len(retained) / max(0.01, elapsed), 1),
            "unique_strata": len(self.stratum_counts),
            "unique_motifs": len(self.theme_counts),
        }
        logger.info(
            f"Puzzle curation [{batch_id}] complete: {len(retained):,} retained from "
            f"{scanned_count:,} scanned in {elapsed:.2f}s ({stats['rate_scanned']} puzzles/s)"
        )
        return retained, stats
