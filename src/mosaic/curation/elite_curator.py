"""Elite master chess game curation engine for MOSAIC Experiment 008.

Streams master PGN files directly from Assets/Lichess Elite Database.7z via 7z stdout
piping in O(1) memory, performs opening classification, extracts 24D features,
curates high-level strategic and tactical expert states, and tracks elite player profiles.
"""

from collections import Counter
import io
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import chess
import chess.pgn

from mosaic.curation.curator import parse_clock_seconds
from mosaic.curation.diversity import classify_speed_tier
from mosaic.curation.features import LightweightStateFeatureExtractor
from mosaic.curation.openings import OpeningClassifier
from mosaic.curation.player_profiler import PlayerProfiler
from mosaic.curation.schema import UnifiedCuratedState
from mosaic.utils.hashing import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("curation.elite")

DEFAULT_7Z_PATH = Path("Assets") / "Lichess Elite Database.7z"


class EliteCurator:
    """Streams and curates high-information master states from Lichess Elite Database."""

    def __init__(
        self,
        archive_7z_path: Optional[Path] = None,
        openings_zip_path: Optional[Path] = None,
        player_profiler: Optional[PlayerProfiler] = None,
        min_game_plies: int = 16,
        positions_per_game_max: int = 3,
        max_per_stratum: int = 40,
    ) -> None:
        self.archive_path = Path(archive_7z_path or DEFAULT_7Z_PATH)
        self.min_game_plies = min_game_plies
        self.positions_per_game_max = positions_per_game_max
        self.max_per_stratum = max_per_stratum

        self.classifier = OpeningClassifier(openings_zip_path)
        self.feature_extractor = LightweightStateFeatureExtractor()
        self.player_profiler = player_profiler or PlayerProfiler()

        self.stratum_counts: Counter = Counter()

    def stream_and_curate(
        self,
        target_positions: int = 25000,
        max_games_scan: int = 20000,
        month_filename: str = "Lichess Elite Database/lichess_elite_2018-01.pgn",
        batch_id: str = "ELITE_BATCH_01",
    ) -> Tuple[List[UnifiedCuratedState], Dict[str, Any]]:
        """Stream elite games from 7z archive, curate expert states, and return records."""
        if not self.archive_path.exists():
            raise FileNotFoundError(f"Elite 7z archive not found: {self.archive_path}")

        t0 = time.perf_counter()
        retained: List[UnifiedCuratedState] = []
        scanned_count = 0
        valid_games = 0
        seen_fens: Set[str] = set()

        cmd = ["7z", "e", str(self.archive_path), month_filename, "-so"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        text_stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace")

        try:
            while scanned_count < max_games_scan and len(retained) < target_positions:
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break

                scanned_count += 1
                headers = game.headers

                # Check game validity
                white_elo_str = headers.get("WhiteElo", "?")
                black_elo_str = headers.get("BlackElo", "?")
                try:
                    white_elo = int(white_elo_str)
                    black_elo = int(black_elo_str)
                    avg_elo = (white_elo + black_elo) / 2.0
                except (ValueError, TypeError):
                    white_elo = None
                    black_elo = None
                    avg_elo = 2300.0

                time_control = headers.get("TimeControl", "?")
                speed_tier = classify_speed_tier(time_control)
                result_str = headers.get("Result", "*")
                white_player = headers.get("White", "Unknown")
                black_player = headers.get("Black", "Unknown")
                game_url = headers.get("Site", None)
                event = headers.get("Event", "Rated Elite Game")
                termination = headers.get("Termination", "Normal")

                # Fast move list extraction from game node AST (zero board overhead)
                moves_data: List[Tuple[chess.Move, Optional[float]]] = []
                node = game
                while node.variations:
                    next_node = node.variation(0)
                    moves_data.append((next_node.move, parse_clock_seconds(next_node.comment)))
                    node = next_node

                if len(moves_data) < self.min_game_plies:
                    continue

                valid_games += 1
                played_moves_uci = [m[0].uci() for m in moves_data]

                # Classify opening
                opening_match = self.classifier.classify(played_moves_uci)
                book_depth = opening_match.matched_ply if opening_match else 0
                eco = headers.get("ECO", opening_match.eco if opening_match else "A00")
                opening_name = headers.get("Opening", opening_match.name if opening_match else "Unknown")
                opening_family = opening_match.family if opening_match else "Unknown"

                # Record player statistics
                if self.player_profiler:
                    self.player_profiler.record_game(
                        player_name=white_player,
                        color="white",
                        elo=white_elo or 2300,
                        time_control=time_control,
                        result=result_str,
                        termination=termination,
                        opening_family=opening_family,
                        eco=eco,
                    )
                    self.player_profiler.record_game(
                        player_name=black_player,
                        color="black",
                        elo=black_elo or 2300,
                        time_control=time_control,
                        result=result_str,
                        termination=termination,
                        opening_family=opening_family,
                        eco=eco,
                    )

                # Select candidate plies past opening book (stride by 2 to sample diverse half-moves)
                start_ply = max(10, book_depth + 1)
                total_plies = len(moves_data)
                if start_ply >= total_plies:
                    continue

                candidate_plies = list(range(start_ply, total_plies, 2))

                # Monotonic board replay (single board instance, zero deep copying)
                board = game.board()
                curr_ply = 0
                game_retained = 0
                evals_in_game = 0

                for target_ply in candidate_plies:
                    if game_retained >= self.positions_per_game_max:
                        break
                    if len(retained) >= target_positions:
                        break
                    if evals_in_game >= 12 and game_retained >= 1:
                        break
                    if evals_in_game >= 24:
                        break

                    # Advance board monotonically to target_ply - 1
                    while curr_ply < target_ply - 1:
                        board.push(moves_data[curr_ply][0])
                        curr_ply += 1

                    fen = board.fen()
                    if fen in seen_fens:
                        continue

                    evals_in_game += 1

                    # Extract 24D features
                    features = self.feature_extractor.extract(board)

                    # Elite Strategic/Tactical Filter:
                    # Require either high tactical tension, material asymmetry, or interesting structure
                    tactical_tension = features.tactical_tension_score
                    if tactical_tension < 2 and features.game_phase == "early_middlegame" and features.material_balance == 0:
                        continue

                    stratum_key = f"{opening_family}|{features.pawn_structure_archetype}|{features.game_phase}|master|{speed_tier}"
                    if self.stratum_counts[stratum_key] >= self.max_per_stratum:
                        continue

                    move_to_play, clk = moves_data[target_ply - 1]
                    turn_str = "white" if board.turn == chess.WHITE else "black"
                    uci_move = move_to_play.uci()
                    san_move = board.san(move_to_play)
                    move_num = (target_ply // 2) + 1

                    # Score elite decision state
                    elite_value = round(
                        0.40 * (min(1.0, tactical_tension / 6.0)) +
                        0.30 * (1.0 if features.game_phase in ["late_middlegame", "endgame"] else 0.7) +
                        0.30 * (min(1.0, (avg_elo - 2000) / 600.0)),
                        4
                    )

                    seen_fens.add(fen)
                    self.stratum_counts[stratum_key] += 1
                    game_retained += 1

                    pos_id = generate_id("pos_008_el", fen)
                    game_id = f"el_{month_filename.split('_')[-1].split('.')[0]}_{scanned_count}"

                    record = UnifiedCuratedState(
                        position_id=pos_id,
                        source_type="elite",
                        source_id=game_id,
                        fen=fen,
                        turn=turn_str,
                        game_id=game_id,
                        site_url=game_url,
                        ply=target_ply,
                        move_number=move_num,
                        played_move_uci=uci_move,
                        played_move_san=san_move,
                        move_history=None,
                        result=result_str,
                        white_player=white_player,
                        black_player=black_player,
                        white_elo=white_elo,
                        black_elo=black_elo,
                        avg_elo=avg_elo,
                        rating_tier="master",
                        time_control=time_control,
                        speed_tier=speed_tier,
                        clock_remaining_seconds=clk,
                        eco=eco,
                        opening_name=opening_name,
                        opening_family=opening_family,
                        book_depth_ply=book_depth,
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
                        composite_utility=elite_value,
                        source_value_score=elite_value,
                        diversity_score=1.0,
                        stratum_rarity=1.0 / (1.0 + self.stratum_counts[stratum_key]),
                        nearest_neighbor_distance=1.0,
                        retention_rationale=f"master_expert_decision: {features.game_phase}, tension={tactical_tension}",
                        rationale_tags=["elite_master", features.game_phase, speed_tier],
                        provenance={
                            "source_archive": "Lichess Elite Database.7z",
                            "source_file": month_filename,
                            "game_index": scanned_count,
                            "batch_id": batch_id,
                            "experiment": "008_multi_source_curation",
                        },
                        puzzle_metadata=None,
                        elite_metadata={
                            "event": event,
                            "termination": termination,
                            "white_diff": headers.get("WhiteRatingDiff"),
                            "black_diff": headers.get("BlackRatingDiff"),
                        },
                        opening_metadata=None,
                    )
                    retained.append(record)

                if scanned_count % 2000 == 0:
                    logger.info(
                        f"Elite progress: {scanned_count:,} games scanned, "
                        f"{len(retained):,} retained across {len(self.stratum_counts):,} strata"
                    )

        finally:
            try:
                proc.kill()
            except Exception:
                pass

        elapsed = time.perf_counter() - t0
        stats = {
            "batch_id": batch_id,
            "month_file": month_filename,
            "scanned": scanned_count,
            "valid_games": valid_games,
            "retained": len(retained),
            "elapsed_seconds": round(elapsed, 2),
            "rate_scanned": round(scanned_count / max(0.01, elapsed), 1),
            "rate_curated": round(len(retained) / max(0.01, elapsed), 1),
            "unique_strata": len(self.stratum_counts),
        }
        logger.info(
            f"Elite curation [{batch_id}] complete: {len(retained):,} retained from "
            f"{scanned_count:,} scanned in {elapsed:.2f}s ({stats['rate_scanned']} games/s)"
        )
        return retained, stats
