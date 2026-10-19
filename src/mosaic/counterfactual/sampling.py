"""Deterministic streaming sampler for Lichess standard rated PGN zst archives.

Scales deterministically to 1,000, 10,000, or 100,000+ positions across multiple game phases
without loading the entire archive into memory.
"""

from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import random
import re
from typing import Any, Dict, Iterator, List, Optional, Tuple

import chess
import chess.pgn
import zstandard as zstd
from mosaic.board.move_features import extract_board_features, extract_move_features
from mosaic.utils.hashing import generate_id


def is_human_player(name: str) -> bool:
    """Filter out known bots and engine accounts."""
    if not name:
        return False
    lower = name.lower()
    bot_keywords = ["bot", "computer", "stockfish", "crafty", "komodo", "maia", "rybka", "houdini", "leela"]
    return not any(kw in lower for kw in bot_keywords)


def is_valid_time_control(tc: str) -> bool:
    """Ensure standard chess clock format (e.g. '300+0' or '180+2')."""
    if not tc or tc == "-":
        return False
    return bool(re.match(r"^\d+(\+\d+)?$", tc))


def select_game_plies(total_plies: int, positions_per_game: int = 5) -> List[int]:
    """Select well-spaced plies spanning opening, early/mid/late middlegame, and endgame."""
    min_ply = 10
    max_ply = total_plies - 2  # Ensure next human move exists
    if max_ply < min_ply:
        return []

    span = max_ply - min_ply
    if positions_per_game == 1:
        return [min_ply + span // 2]

    step = span / float(positions_per_game)
    selected = []
    last_p = -1
    for i in range(positions_per_game):
        p = min_ply + int(round((i + 0.5) * step))
        p = max(min_ply, min(max_ply, p))
        if p <= last_p:
            p = last_p + 1
        if p <= max_ply:
            selected.append(p)
            last_p = p

    return selected[:positions_per_game]


class LichessStreamingSampler:
    """Scalable streaming sampler from compressed Lichess PGN archives."""

    def __init__(
        self,
        zst_path: Path,
        random_seed: int = 42,
        min_elo: int = 1200,
        positions_per_game: int = 5,
    ) -> None:
        self.zst_path = Path(zst_path)
        self.random_seed = random_seed
        self.min_elo = min_elo
        self.positions_per_game = positions_per_game

    def sample_positions(
        self, target_position_count: int = 1000
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Stream positions until target_position_count is achieved."""
        random.seed(self.random_seed)
        dctx = zstd.ZstdDecompressor()

        sampled_positions: List[Dict[str, Any]] = []
        games_sampled = 0
        games_scanned = 0

        print(f"[*] Streaming positions from {self.zst_path.name} (target: {target_position_count})...")

        with open(self.zst_path, "rb") as raw_fh:
            with dctx.stream_reader(raw_fh) as stream:
                text_stream = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")

                while len(sampled_positions) < target_position_count:
                    try:
                        game = chess.pgn.read_game(text_stream)
                    except Exception:
                        continue

                    if game is None:
                        break

                    games_scanned += 1
                    headers = game.headers

                    # Quality filters
                    variant = headers.get("Variant", "Standard")
                    if variant not in ["Standard", "?"]:
                        continue
                    event = headers.get("Event", "")
                    if "rated" not in event.lower():
                        continue
                    result = headers.get("Result", "")
                    if result not in ["1-0", "0-1", "1/2-1/2"]:
                        continue
                    termination = headers.get("Termination", "")
                    if termination.lower() == "unterminated":
                        continue

                    white = headers.get("White", "")
                    black = headers.get("Black", "")
                    if not (is_human_player(white) and is_human_player(black)):
                        continue

                    w_elo_str = headers.get("WhiteElo", "")
                    b_elo_str = headers.get("BlackElo", "")
                    if not (w_elo_str.isdigit() and b_elo_str.isdigit()):
                        continue
                    w_elo = int(w_elo_str)
                    b_elo = int(b_elo_str)
                    if w_elo < self.min_elo or b_elo < self.min_elo:
                        continue

                    time_control = headers.get("TimeControl", "")
                    if not is_valid_time_control(time_control):
                        continue

                    # Extract moves
                    moves = list(game.mainline_moves())
                    total_plies = len(moves)
                    if total_plies < 20:
                        continue

                    target_plies = select_game_plies(total_plies, self.positions_per_game)
                    if not target_plies:
                        continue

                    # Play game up to selected plies
                    board = game.board()
                    move_history_uci: List[str] = []
                    curr_ply = 0
                    game_id = headers.get("LichessId") or generate_id(
                        "game", f"{headers.get('Site', '')}_{white}_{black}_{w_elo}_{b_elo}"
                    )

                    game_positions: List[Dict[str, Any]] = []

                    for m in moves:
                        curr_ply += 1
                        if curr_ply in target_plies:
                            # Capture position BEFORE move m is played
                            pos_fen = board.fen()
                            side_to_move = "white" if board.turn == chess.WHITE else "black"
                            pos_id = generate_id("pos", f"{game_id}_{curr_ply}_{pos_fen}")
                            board_feats = extract_board_features(board)
                            move_feats = extract_move_features(board, m.uci())

                            rec = {
                                "position_id": pos_id,
                                "game_id": game_id,
                                "ply": curr_ply,
                                "fullmove_number": board.fullmove_number,
                                "side_to_move": side_to_move,
                                "fen": pos_fen,
                                "move_history": list(move_history_uci),
                                "observed_human_move": m.uci(),
                                "white_elo": w_elo,
                                "black_elo": b_elo,
                                "time_control": time_control,
                                "result": result,
                                "termination": termination,
                                "opening": headers.get("Opening", headers.get("ECO", "Unknown")),
                                "board_features": board_feats,
                                "move_features": move_feats,
                            }
                            game_positions.append(rec)

                        board.push(m)
                        move_history_uci.append(m.uci())

                    if game_positions:
                        games_sampled += 1
                        for pos_rec in game_positions:
                            sampled_positions.append(pos_rec)
                            if len(sampled_positions) >= target_position_count:
                                break

                    if games_sampled % 50 == 0 and game_positions:
                        print(f"    Sampled {len(sampled_positions)}/{target_position_count} positions from {games_sampled} games (scanned {games_scanned})...")

        metadata = {
            "source_dataset": str(self.zst_path.name),
            "random_seed": self.random_seed,
            "min_elo": self.min_elo,
            "positions_per_game": self.positions_per_game,
            "total_games_scanned": games_scanned,
            "total_games_sampled": games_sampled,
            "total_positions_sampled": len(sampled_positions),
        }
        print(f"[+] Sampling complete: {len(sampled_positions)} positions from {games_sampled} human games.")
        return sampled_positions, metadata
