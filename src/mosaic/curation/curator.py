"""Streaming human chess game and state curation engine.

Streams compressed Lichess PGN archives (.pgn.zst) or raw PGN files in O(1) memory,
performs opening classification with the chess-openings Trie, extracts 24D lightweight
state features, filters positions for strategic diversity and behavioral value,
and tracks human player repertoires with strict sample-sufficiency guardrails.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import chess
import chess.pgn
import zstandard

from mosaic.curation.batch_manager import BatchManager, BatchRecord
from mosaic.curation.diversity import (
    BehavioralValueScorer,
    StrategicDiversityFilter,
    classify_rating_tier,
    classify_speed_tier,
)
from mosaic.curation.features import (
    LightweightStateFeatureExtractor,
    LightweightStateFeatures,
)
from mosaic.curation.openings import OpeningClassifier
from mosaic.curation.player_profiler import PlayerProfiler
from mosaic.utils.hashing import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("curation.curator")


def parse_clock_seconds(comment: str) -> Optional[float]:
    """Extract remaining clock in seconds from PGN comment [%clk H:MM:SS]."""
    if not comment:
        return None
    m = re.search(r"\[%clk\s+([0-9:]+(?:\.[0-9]+)?)\]", comment)
    if not m:
        return None
    raw = m.group(1)
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        elif len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        elif len(parts) == 1:
            return float(parts[0])
    except (ValueError, IndexError):
        return None
    return None


@dataclass
class CuratedPositionRecord:
    """Full provenance and feature record for a retained human position."""
    position_id: str
    game_id: str
    site_url: str
    ply: int
    move_number: int
    turn: str  # "white" or "black"
    fen: str
    played_move_uci: str
    played_move_san: str

    # Game & Player context
    white_player: str
    black_player: str
    white_elo: Optional[int]
    black_elo: Optional[int]
    avg_elo: Optional[float]
    rating_tier: str
    time_control: str
    speed_tier: str
    clock_remaining_seconds: Optional[float]

    # Opening classification
    eco: str
    opening_name: str
    opening_family: str
    book_depth_ply: int

    # Structural & tactical features
    pawn_structure_archetype: str
    game_phase: str
    legal_moves_count: int
    is_check: bool
    tactical_tension_score: int
    hanging_pieces_count: int
    material_balance: int
    material_asymmetry: int
    opposite_colored_bishops: bool

    # Diversity & Behavioral metrics
    composite_utility: float
    behavioral_score: float
    diversity_score: float
    stratum_rarity: float
    nearest_neighbor_distance: float
    stratum_key: str
    retention_rationale: str
    rationale_tags: List[str]
    feature_vector_24d: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class StreamingCurator:
    """Streams games from .pgn.zst or .pgn and curates high-information positions."""

    def __init__(
        self,
        openings_zip_path: Optional[Path] = None,
        target_positions: int = 500,
        max_games_scan: Optional[int] = 5000,
        positions_per_game_max: int = 3,
        min_game_plies: int = 16,
        min_elo: Optional[int] = None,
        diversity_filter: Optional[StrategicDiversityFilter] = None,
        player_profiler: Optional[PlayerProfiler] = None,
    ):
        self.target_positions = target_positions
        self.max_games_scan = max_games_scan
        self.positions_per_game_max = positions_per_game_max
        self.min_game_plies = min_game_plies
        self.min_elo = min_elo

        # Initialize opening classifier
        if openings_zip_path is None:
            openings_zip_path = Path("Assets") / "chess-openings-master.zip"
            if not openings_zip_path.exists():
                repo_root = Path(__file__).resolve().parents[3]
                openings_zip_path = repo_root / "Assets" / "chess-openings-master.zip"

        logger.info(f"Loading openings classifier from: {openings_zip_path}")
        self.classifier = OpeningClassifier.from_zip(openings_zip_path)

        # Initialize feature extractor
        self.extractor = LightweightStateFeatureExtractor()

        # Initialize diversity filter
        self.diversity_filter = diversity_filter or StrategicDiversityFilter(
            target_positions=target_positions
        )

        # Initialize player profiler
        self.player_profiler = player_profiler or PlayerProfiler(min_sample_threshold=5)

    def _open_pgn_stream(self, file_path: Path):
        """Open a streaming text reader for either .pgn.zst or .pgn."""
        if str(file_path).endswith(".zst"):
            fh = open(file_path, "rb")
            dctx = zstandard.ZstdDecompressor()
            stream_reader = dctx.stream_reader(fh, read_size=131072)
            text_stream = io.TextIOWrapper(stream_reader, encoding="utf-8", errors="replace")
            return fh, text_stream
        else:
            fh = open(file_path, "r", encoding="utf-8", errors="replace")
            return fh, fh


    def _process_single_game(
        self,
        game: chess.pgn.Game,
        game_abs_index: int,
    ) -> Tuple[bool, List[CuratedPositionRecord], int]:
        """Extracts and evaluates candidate positions from a single chess game.

        Returns:
            Tuple of (is_valid: bool, retained_records: List[CuratedPositionRecord], candidate_evaluations: int)
        """
        headers = game.headers
        white = headers.get("White", "?")
        black = headers.get("Black", "?")
        variant = headers.get("Variant", "Standard")
        if variant not in {"Standard", "standard", "?"}:
            return False, [], 0

        w_elo_str = headers.get("WhiteElo", "?")
        b_elo_str = headers.get("BlackElo", "?")
        w_elo = int(w_elo_str) if w_elo_str.isdigit() else None
        b_elo = int(b_elo_str) if b_elo_str.isdigit() else None

        if self.min_elo:
            if (w_elo and w_elo < self.min_elo) or (b_elo and b_elo < self.min_elo):
                return False, [], 0

        time_control = headers.get("TimeControl", "-")
        result = headers.get("Result", "*")
        termination = headers.get("Termination", "Normal")
        site = headers.get("Site", "")
        game_id = site.split("/")[-1] if "/" in site else f"game_{game_abs_index}"

        rating_tier = classify_rating_tier(w_elo, b_elo)
        speed_tier = classify_speed_tier(time_control)
        avg_elo = (
            round((w_elo + b_elo) / 2.0, 1)
            if (w_elo is not None and b_elo is not None)
            else None
        )

        mainline = list(game.mainline())
        total_plies = len(mainline)
        if total_plies < self.min_game_plies:
            return False, [], 0

        # Opening classification
        uci_moves = [node.move.uci() for node in mainline]
        opening_match = self.classifier.classify(uci_moves)
        eco = opening_match.eco or headers.get("ECO", "A00")
        opening_name = opening_match.name or headers.get("Opening", "Unknown")
        opening_family = opening_match.family
        book_ply = opening_match.matched_ply

        # Update player profiler
        self.player_profiler.record_game(
            player_name=white,
            color="white",
            elo=w_elo or 1500,
            time_control=time_control,
            result=result,
            termination=termination,
            opening_family=opening_family,
            eco=eco,
        )
        self.player_profiler.record_game(
            player_name=black,
            color="black",
            elo=b_elo or 1500,
            time_control=time_control,
            result=result,
            termination=termination,
            opening_family=opening_family,
            eco=eco,
        )

        min_candidate_ply = max(10, book_ply + 1)
        max_candidate_ply = total_plies - 2
        if max_candidate_ply < min_candidate_ply:
            return True, [], 0

        candidate_plies: List[int] = []
        stride = max(4, (max_candidate_ply - min_candidate_ply) // 6)
        for p in range(min_candidate_ply, max_candidate_ply + 1, stride):
            candidate_plies.append(p)

        retained: List[CuratedPositionRecord] = []
        candidate_evaluations = 0
        board = game.board()
        curr_ply = 0

        for node in mainline:
            curr_ply += 1
            if curr_ply in candidate_plies and len(retained) < self.positions_per_game_max:
                if not board.is_game_over() and board.legal_moves.count() > 0:
                    candidate_evaluations += 1
                    clock_rem = parse_clock_seconds(node.comment)
                    features = self.extractor.extract(board, curr_ply)

                    should_retain, utility, meta = self.diversity_filter.evaluate_candidate(
                        features=features,
                        board=board,
                        opening_family=opening_family,
                        rating_tier=rating_tier,
                        speed_tier=speed_tier,
                        clock_remaining=clock_rem,
                    )

                    if should_retain:
                        self.diversity_filter.commit_retained(
                            features=features,
                            opening_family=opening_family,
                            rating_tier=rating_tier,
                            speed_tier=speed_tier,
                            fen=board.fen(),
                        )

                        active_player = white if board.turn == chess.WHITE else black
                        p_profile = self.player_profiler._players.get(active_player)
                        if p_profile:
                            p_profile["structures"][features.pawn_structure_archetype] += 1

                        pos_id = generate_id("pos_007", f"{game_id}_{curr_ply}_{board.fen()}")
                        rec = CuratedPositionRecord(
                            position_id=pos_id,
                            game_id=game_id,
                            site_url=site or f"https://lichess.org/{game_id}",
                            ply=curr_ply,
                            move_number=(curr_ply + 1) // 2,
                            turn="white" if board.turn == chess.WHITE else "black",
                            fen=board.fen(),
                            played_move_uci=node.move.uci(),
                            played_move_san=board.san(node.move),
                            white_player=white,
                            black_player=black,
                            white_elo=w_elo,
                            black_elo=b_elo,
                            avg_elo=avg_elo,
                            rating_tier=rating_tier,
                            time_control=time_control,
                            speed_tier=speed_tier,
                            clock_remaining_seconds=clock_rem,
                            eco=eco,
                            opening_name=opening_name,
                            opening_family=opening_family,
                            book_depth_ply=book_ply,
                            pawn_structure_archetype=features.pawn_structure_archetype,
                            game_phase=features.game_phase,
                            legal_moves_count=features.legal_moves_count,
                            is_check=features.is_check,
                            tactical_tension_score=features.tactical_tension_score,
                            hanging_pieces_count=features.hanging_pieces_white + features.hanging_pieces_black,
                            material_balance=features.material_balance,
                            material_asymmetry=features.material_asymmetry,
                            opposite_colored_bishops=features.opposite_colored_bishops,
                            composite_utility=meta["composite_utility"],
                            behavioral_score=meta["behavioral_score"],
                            diversity_score=meta["diversity_score"],
                            stratum_rarity=meta["stratum_rarity"],
                            nearest_neighbor_distance=meta["nearest_neighbor_distance"],
                            stratum_key=meta["stratum"],
                            retention_rationale=meta["rationale_summary"],
                            rationale_tags=meta["rationale_tags"],
                            feature_vector_24d=features.to_vector(),
                        )
                        retained.append(rec)

            board.push(node.move)

        return True, retained, candidate_evaluations

    def curate_archive(
        self,
        archive_path: Path,
    ) -> Tuple[List[CuratedPositionRecord], Dict[str, Any]]:
        """Run single-pass streaming curation across the given archive."""
        logger.info(f"Starting streaming curation from: {archive_path}")
        start_time = time.perf_counter()

        fh, text_stream = self._open_pgn_stream(archive_path)
        retained_records: List[CuratedPositionRecord] = []
        games_scanned = 0
        games_valid = 0
        candidate_evaluations = 0

        try:
            while True:
                if self.max_games_scan and games_scanned >= self.max_games_scan:
                    logger.info(f"Reached max_games_scan limit ({self.max_games_scan})")
                    break

                if len(retained_records) >= self.target_positions:
                    logger.info(f"Reached target_positions goal ({self.target_positions})")
                    break

                game = chess.pgn.read_game(text_stream)
                if game is None:
                    logger.info("Reached end of PGN stream")
                    break

                games_scanned += 1
                is_valid, retained_from_game, evals_in_game = self._process_single_game(
                    game, games_scanned
                )
                candidate_evaluations += evals_in_game

                if is_valid:
                    games_valid += 1
                    retained_records.extend(retained_from_game)

                if games_scanned % 500 == 0 or len(retained_records) >= self.target_positions:
                    logger.info(
                        f"Scanned {games_scanned} games ({games_valid} valid) | "
                        f"Evaluated {candidate_evaluations} candidates | "
                        f"Retained {len(retained_records)}/{self.target_positions} positions"
                    )
        finally:
            fh.close()

        elapsed = time.perf_counter() - start_time
        diversity_summary = self.diversity_filter.get_diversity_summary()

        stats = {
            "archive_source": str(archive_path),
            "games_scanned": games_scanned,
            "games_valid": games_valid,
            "candidate_evaluations": candidate_evaluations,
            "retained_count": len(retained_records),
            "retention_rate_pct": round(
                (len(retained_records) / max(1, candidate_evaluations)) * 100.0, 2
            ),
            "elapsed_seconds": round(elapsed, 2),
            "games_per_second": round(games_scanned / max(0.001, elapsed), 1),
            "candidates_per_second": round(candidate_evaluations / max(0.001, elapsed), 1),
            "diversity_metrics": diversity_summary,
        }

        logger.info(
            f"Curation complete: {len(retained_records)} positions retained from "
            f"{games_scanned} games in {elapsed:.2f}s ({stats['games_per_second']} games/s)"
        )
        return retained_records, stats

    def run_batch(
        self,
        archive_path: Path,
        batch_id: Optional[str] = None,
        output_dir: Optional[Path] = None,
        max_batch_duration_seconds: float = 55 * 60,
        max_games_this_batch: Optional[int] = None,
        target_positions: Optional[int] = None,
    ) -> Tuple[BatchRecord, Dict[str, Any]]:
        """Executes a single time-bounded, crash-safe curation batch stopping at a clean game boundary.

        Guarantees zero duplicate games or positions upon resumption by restoring the exact
        filter, deduplication, and profiler states from checkpoints and skipping prior games in O(1) time.
        """
        output_dir = output_dir or Path("data/processed/experiments/007_data_curation")
        batch_manager = BatchManager(output_dir)

        if batch_id is None:
            batch_id = batch_manager.get_next_batch_id()

        # Check for previous checkpoint
        checkpoint = batch_manager.load_latest_checkpoint()
        if checkpoint:
            start_game_index = checkpoint.get("current_stream_game_index", 0)
            self.diversity_filter = StrategicDiversityFilter.from_dict(checkpoint["diversity_state"])
            self.player_profiler = PlayerProfiler.from_dict(checkpoint["player_profiler_state"])
            logger.info(
                f"Resuming Experiment 007 from game index {start_game_index:,} for batch {batch_id} "
                f"(previously curated {checkpoint.get('total_positions_curated', 0):,} positions)"
            )
        else:
            start_game_index = 0
            logger.info(f"Starting initial Experiment 007 batch {batch_id} from game index 0")

        started_at = datetime.now(timezone.utc).isoformat()
        batch_start_time = time.perf_counter()

        fh, text_stream = self._open_pgn_stream(archive_path)

        # Fast-forward to start_game_index using high-speed skip_game
        if start_game_index > 0:
            logger.info(f"Fast-forwarding stream past {start_game_index:,} previously processed games...")
            ff_start = time.perf_counter()
            for _ in range(start_game_index):
                skipped = chess.pgn.skip_game(text_stream)
                if not skipped:
                    logger.warning("Reached end of PGN stream during fast-forward!")
                    break
            ff_elapsed = time.perf_counter() - ff_start
            logger.info(
                f"Fast-forward complete: {start_game_index:,} games in {ff_elapsed:.2f}s "
                f"({start_game_index / max(0.001, ff_elapsed):.1f} games/s)"
            )

        batch_retained: List[CuratedPositionRecord] = []
        games_scanned = 0
        games_valid = 0
        candidate_evaluations = 0

        try:
            while True:
                elapsed = time.perf_counter() - batch_start_time

                # 1. Time boundary check: Stop cleanly before hitting deadline
                if elapsed >= max_batch_duration_seconds:
                    logger.info(
                        f"Target batch duration reached ({elapsed:.1f}s >= {max_batch_duration_seconds:.1f}s). "
                        f"Stopping cleanly at game boundary index {start_game_index + games_scanned:,}."
                    )
                    break

                # 2. Batch game scan limit check
                if max_games_this_batch and games_scanned >= max_games_this_batch:
                    logger.info(
                        f"Batch game limit reached ({games_scanned:,} >= {max_games_this_batch:,}). "
                        f"Stopping cleanly at game boundary index {start_game_index + games_scanned:,}."
                    )
                    break

                # 3. Overall target positions check
                if target_positions and (self.diversity_filter.retained_count >= target_positions):
                    logger.info(
                        f"Target positions goal reached ({self.diversity_filter.retained_count:,} >= {target_positions:,}). "
                        f"Stopping cleanly at game boundary index {start_game_index + games_scanned:,}."
                    )
                    break

                # Read next game
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    logger.info("Reached end of PGN archive stream.")
                    break

                games_scanned += 1
                curr_abs_index = start_game_index + games_scanned

                is_valid, retained_from_game, evals_in_game = self._process_single_game(
                    game, curr_abs_index
                )
                candidate_evaluations += evals_in_game

                if is_valid:
                    games_valid += 1
                    batch_retained.extend(retained_from_game)

                if games_scanned % 500 == 0:
                    curr_elapsed = time.perf_counter() - batch_start_time
                    logger.info(
                        f"[{batch_id}] Scanned {games_scanned:,} games ({games_valid:,} valid) | "
                        f"Retained {len(batch_retained):,} in batch ({self.diversity_filter.retained_count:,} total) | "
                        f"Elapsed {curr_elapsed:.1f}s ({games_scanned / max(0.001, curr_elapsed):.1f} games/s)"
                    )
        finally:
            fh.close()

        elapsed_total = time.perf_counter() - batch_start_time
        completed_at = datetime.now(timezone.utc).isoformat()
        end_game_index = start_game_index + games_scanned

        diversity_summary = self.diversity_filter.get_diversity_summary()
        batch_stats = {
            "batch_id": batch_id,
            "archive_source": str(archive_path.name),
            "start_game_index": start_game_index,
            "end_game_index": end_game_index,
            "games_scanned": games_scanned,
            "games_valid": games_valid,
            "candidate_evaluations": candidate_evaluations,
            "positions_retained_in_batch": len(batch_retained),
            "total_curated_positions": self.diversity_filter.retained_count,
            "elapsed_seconds": round(elapsed_total, 2),
            "games_per_second": round(games_scanned / max(0.001, elapsed_total), 1),
            "positions_per_second": round(len(batch_retained) / max(0.001, elapsed_total), 2),
            "diversity_metrics": diversity_summary,
        }

        # Atomically commit batch to BatchManager
        batch_record = batch_manager.commit_batch(
            batch_id=batch_id,
            start_game_index=start_game_index,
            end_game_index=end_game_index,
            games_scanned=games_scanned,
            games_valid=games_valid,
            retained_positions=[rec.to_dict() for rec in batch_retained],
            diversity_state=self.diversity_filter.to_dict(),
            player_profiler_state=self.player_profiler.to_dict(),
            player_profiles=[p.to_dict() for p in self.player_profiler.get_all_profiles(min_games=1)],
            stats=batch_stats,
            started_at=started_at,
            completed_at=completed_at,
        )

        logger.info(
            f"Completed batch {batch_id}: {len(batch_retained):,} positions from {games_scanned:,} games "
            f"in {elapsed_total:.2f}s ({batch_stats['games_per_second']} games/s). Clean boundary: {end_game_index:,}."
        )

        return batch_record, batch_stats
