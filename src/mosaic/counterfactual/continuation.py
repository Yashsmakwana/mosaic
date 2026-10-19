"""Downstream game continuation extraction for real human chess games.

Extracts the true observational continuation move that followed each parent position
in the original Lichess game.
"""

from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.pgn
import zstandard as zstd
from mosaic.counterfactual.sampling import generate_id
from mosaic.utils.logging import get_logger

logger = get_logger("counterfactual.continuation")


def extract_downstream_continuations(
    archive_path: Path,
    positions: List[Dict[str, Any]],
    random_seed: int = 42,
    min_elo: int = 1200,
) -> Dict[str, str]:
    """Map position_id to the exact UCI opponent reply that followed in the real game.
    
    Streams the Lichess archive deterministically with the same filters and seed used
    during sampling.
    """
    archive_path = Path(archive_path)
    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    # Group target positions by game_id
    pos_by_game: Dict[str, List[Dict[str, Any]]] = {}
    for p in positions:
        pos_by_game.setdefault(p["game_id"], []).append(p)

    target_count = len(positions)
    continuation_map: Dict[str, str] = {}
    dctx = zstd.ZstdDecompressor()

    with open(archive_path, "rb") as raw_fh:
        with dctx.stream_reader(raw_fh) as stream:
            text_stream = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")

            while len(continuation_map) < target_count:
                try:
                    game = chess.pgn.read_game(text_stream)
                except Exception:
                    continue
                if game is None:
                    break

                headers = game.headers
                variant = headers.get("Variant", "Standard")
                if variant not in ["Standard", "?"] or "rated" not in headers.get("Event", "").lower():
                    continue

                w_elo_str = headers.get("WhiteElo", "0")
                b_elo_str = headers.get("BlackElo", "0")
                if not (w_elo_str.isdigit() and b_elo_str.isdigit()):
                    continue
                w_elo = int(w_elo_str)
                b_elo = int(b_elo_str)
                if w_elo < min_elo or b_elo < min_elo:
                    continue

                moves = list(game.mainline_moves())
                if len(moves) < 20:
                    continue

                white = headers.get("White", "Unknown")
                black = headers.get("Black", "Unknown")
                game_id = headers.get("LichessId") or generate_id(
                    "game", f"{headers.get('Site', '')}_{white}_{black}_{w_elo}_{b_elo}"
                )

                if game_id in pos_by_game:
                    for p in pos_by_game[game_id]:
                        ply = p["ply"]  # 1-indexed ply: observed_human_move is at moves[ply-1]
                        if ply < len(moves):
                            opp_move = moves[ply].uci()
                            continuation_map[p["position_id"]] = opp_move

    logger.info(
        f"Extracted {len(continuation_map)}/{target_count} downstream opponent continuations."
    )
    return continuation_map
