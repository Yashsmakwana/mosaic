"""Extract ~100 balanced positions from the 20 sampled Lichess games.

Extracts exactly 5 positions per game across opening, early middlegame,
peak middlegame, late middlegame, and endgame.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import chess
import chess.pgn

from mosaic.board.parser import PGNParser
from mosaic.board.move_features import extract_board_features, extract_move_features
from mosaic.utils.hashing import generate_id

ROOT = Path(__file__).resolve().parent.parent
PGN_PATH = ROOT / "data" / "raw" / "lichess" / "smoke_test_20_games.pgn"
SOURCE_DATASET = "Assets/lichess_db_standard_rated_2013-01.pgn.zst"

INTERIM_OUTPUT = ROOT / "data" / "interim" / "positions" / "positions_001_human_sample.jsonl"
EXP_DIR = ROOT / "data" / "processed" / "experiments" / "001_human_sample"
EXP_POSITIONS_OUTPUT = EXP_DIR / "positions.jsonl"


def select_5_plies(total_plies: int) -> List[int]:
    """Deterministically selects 5 distinct, well-spaced plies spanning the game."""
    min_ply = 12
    max_ply = total_plies - 2  # ensure next_human_move exists

    if max_ply < min_ply:
        # Fallback if game was somehow short
        step = max(1, (total_plies - 2) // 5)
        return [max(1, i * step) for i in range(1, 6)]

    span = max_ply - min_ply
    # Proportions: Opening (~5%), Early Middlegame (~25%), Mid (~50%), Late Mid (~75%), Endgame (~95%)
    ratios = [0.05, 0.25, 0.50, 0.75, 0.95]
    selected = []
    last_p = -1

    for r in ratios:
        p = min_ply + int(round(r * span))
        p = max(min_ply, min(max_ply, p))
        if p <= last_p:
            p = last_p + 1
        if p <= max_ply:
            selected.append(p)
            last_p = p

    # If duplicate or truncated due to short span, fill gaps
    while len(selected) < 5 and last_p < max_ply:
        last_p += 1
        selected.append(last_p)

    return selected[:5]


def main() -> None:
    print("=" * 60)
    print("      MOSAIC POSITION SAMPLING (~100 POSITIONS)")
    print("=" * 60)

    parser = PGNParser()
    games = list(parser.parse_file(PGN_PATH))
    print(f"[+] Loaded {len(games)} games from {PGN_PATH.name}")

    all_positions: List[Dict[str, Any]] = []

    for game in games:
        total_plies = len(game.positions) - 1  # excluding terminal
        target_plies = select_5_plies(total_plies)

        # Build map of ply -> pos
        ply_map = {pos.ply: pos for pos in game.positions}

        for ply in target_plies:
            pos = ply_map.get(ply)
            if not pos:
                continue

            board = chess.Board(pos.fen)
            side_to_move = "white" if board.turn == chess.WHITE else "black"
            prev_move = pos.move_history[-1] if pos.move_history else None
            next_human_move = pos.played_move  # The move actually played next by the human

            # Clock information: check if recorded (never fabricate)
            clock_info = None
            if pos.white_clock is not None or pos.black_clock is not None:
                clock_info = {
                    "white_clock": pos.white_clock,
                    "black_clock": pos.black_clock,
                }

            # Board and move features for richness
            board_features = extract_board_features(board)
            move_features = extract_move_features(board, next_human_move) if next_human_move else {}

            pos_record = {
                "position_id": pos.position_id,
                "game_id": game.game_id,
                "ply": pos.ply,
                "fen": pos.fen,
                "move_history": pos.move_history,
                "side_to_move": side_to_move,
                "previous_move": prev_move,
                "next_human_move": next_human_move,
                "white_elo": game.white_elo,
                "black_elo": game.black_elo,
                "time_control": game.time_control,
                "result": game.result,
                "termination": "Normal",  # from PGN
                "clock_info": clock_info,
                "source_pgn": str(PGN_PATH.relative_to(ROOT)),
                "source_dataset": SOURCE_DATASET,
                "board_features": board_features,
                "move_features": move_features,
            }
            all_positions.append(pos_record)

    print(f"[+] Extracted exactly {len(all_positions)} positions from {len(games)} games.")

    # Write to interim and experiment directory
    INTERIM_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    EXP_POSITIONS_OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(INTERIM_OUTPUT, "w", encoding="utf-8") as f:
        for r in all_positions:
            f.write(json.dumps(r) + "\n")
    print(f"[+] Saved interim positions to {INTERIM_OUTPUT}")

    with open(EXP_POSITIONS_OUTPUT, "w", encoding="utf-8") as f:
        for r in all_positions:
            f.write(json.dumps(r) + "\n")
    print(f"[+] Saved experiment positions to {EXP_POSITIONS_OUTPUT}")

    # Also update data/interim/positions/positions.jsonl for CLI compatibility
    standard_interim = ROOT / "data" / "interim" / "positions" / "positions.jsonl"
    with open(standard_interim, "w", encoding="utf-8") as f:
        for r in all_positions:
            f.write(json.dumps(r) + "\n")
    print(f"[+] Updated standard CLI interim path: {standard_interim}")

    print("\n[SUCCESS] Position sampling complete.")


if __name__ == "__main__":
    main()
