"""Sample 20 controlled human-vs-human games from Lichess zst compressed PGN."""

import hashlib
import io
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import chess.pgn
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
ASSET_PATH = ROOT / "Assets" / "lichess_db_standard_rated_2013-01.pgn.zst"
OUTPUT_DIR = ROOT / "data" / "raw" / "lichess"
OUTPUT_PGN = OUTPUT_DIR / "smoke_test_20_games.pgn"
OUTPUT_MANIFEST = OUTPUT_DIR / "smoke_test_manifest.json"

RANDOM_SEED = 42
TARGET_GAME_COUNT = 20
MIN_PLIES = 30  # At least 15 moves for opening/middlegame/endgame sampling


def compute_sha256(filepath: Path) -> str:
    print(f"[*] Computing SHA-256 for {filepath.name}...")
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024 * 4):
            sha256.update(chunk)
    return sha256.hexdigest()


def is_human_player(name: str) -> bool:
    if not name:
        return False
    lower = name.lower()
    bot_keywords = ["bot", "computer", "stockfish", "crafty", "komodo", "maia", "rybka", "houdini"]
    return not any(kw in lower for kw in bot_keywords)


def is_valid_time_control(tc: str) -> bool:
    if not tc or tc == "-":
        return False
    return bool(re.match(r"^\d+(\+\d+)?$", tc))


def main() -> None:
    print("=" * 60)
    print("    LICHESS 20-GAME CONTROLLED SAMPLE EXTRACTION")
    print("=" * 60)

    if not OUTPUT_DIR.exists():
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
    asset_sha256 = compute_sha256(ASSET_PATH)
    print(f"[+] Source SHA-256: {asset_sha256}")

    # Set deterministic random seed
    random.seed(RANDOM_SEED)

    # We stream candidate games that meet all strict quality criteria
    candidate_games: List[chess.pgn.Game] = []
    max_scan_candidates = 150  # Gather candidate pool to sample deterministically

    print("[*] Streaming games from zst archive...")
    dctx = zstd.ZstdDecompressor()
    with open(ASSET_PATH, "rb") as raw_fh:
        with dctx.stream_reader(raw_fh) as stream:
            text_stream = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
            game_idx = 0

            while True:
                try:
                    game = chess.pgn.read_game(text_stream)
                except Exception as e:
                    print(f"[!] Warning: PGN parse error: {e}")
                    continue

                if game is None:
                    break

                game_idx += 1
                headers = game.headers

                # Criteria 1: Standard chess
                variant = headers.get("Variant", "Standard")
                if variant not in ["Standard", "?"]:
                    continue

                # Criteria 2: Rated
                event = headers.get("Event", "")
                if "rated" not in event.lower():
                    continue

                # Criteria 3: Completed game
                result = headers.get("Result", "")
                if result not in ["1-0", "0-1", "1/2-1/2"]:
                    continue
                termination = headers.get("Termination", "")
                if termination.lower() == "unterminated":
                    continue

                # Criteria 4: Human players
                white = headers.get("White", "")
                black = headers.get("Black", "")
                if not (is_human_player(white) and is_human_player(black)):
                    continue

                # Criteria 5: Valid Elo ratings
                w_elo_str = headers.get("WhiteElo", "")
                b_elo_str = headers.get("BlackElo", "")
                if not (w_elo_str.isdigit() and b_elo_str.isdigit()):
                    continue
                w_elo = int(w_elo_str)
                b_elo = int(b_elo_str)
                if w_elo < 1000 or b_elo < 1000:
                    continue

                # Criteria 6: Valid TimeControl
                tc = headers.get("TimeControl", "")
                if not is_valid_time_control(tc):
                    continue

                # Criteria 7: Sufficient length
                # Count plies
                plies = 0
                node = game
                while node.variations:
                    node = node.variation(0)
                    plies += 1

                if plies < MIN_PLIES:
                    continue

                candidate_games.append(game)
                if len(candidate_games) >= max_scan_candidates:
                    print(f"[+] Reached candidate pool of {len(candidate_games)} games from {game_idx} scanned.")
                    break

    if len(candidate_games) < TARGET_GAME_COUNT:
        raise RuntimeError(f"Found only {len(candidate_games)} qualifying games, needed {TARGET_GAME_COUNT}")

    # Deterministic selection using fixed seed
    selected_games = random.sample(candidate_games, TARGET_GAME_COUNT)
    print(f"[+] Selected {len(selected_games)} games deterministically with seed={RANDOM_SEED}")

    # Write smoke_test_20_games.pgn
    manifest_games = []
    with open(OUTPUT_PGN, "w", encoding="utf-8") as out_pgn:
        for idx, g in enumerate(selected_games, start=1):
            g.headers["GameIndex"] = str(idx)
            exporter = chess.pgn.FileExporter(out_pgn)
            g.accept(exporter)

            # Plies count
            p_count = 0
            n = g
            while n.variations:
                n = n.variation(0)
                p_count += 1

            manifest_games.append({
                "game_index": idx,
                "site": g.headers.get("Site", ""),
                "white": g.headers.get("White", ""),
                "black": g.headers.get("Black", ""),
                "white_elo": int(g.headers.get("WhiteElo", 0)),
                "black_elo": int(g.headers.get("BlackElo", 0)),
                "time_control": g.headers.get("TimeControl", ""),
                "result": g.headers.get("Result", ""),
                "termination": g.headers.get("Termination", ""),
                "eco": g.headers.get("ECO", ""),
                "total_plies": p_count,
            })

    print(f"[+] Saved 20 games to {OUTPUT_PGN}")

    # Write smoke_test_manifest.json
    manifest = {
        "manifest_version": "1.0",
        "dataset_name": "Lichess Standard Rated 2013-01 Controlled Smoke Sample",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": {
            "path": "Assets/lichess_db_standard_rated_2013-01.pgn.zst",
            "sha256": asset_sha256,
            "format": "zstandard compressed PGN",
        },
        "selection_parameters": {
            "random_seed": RANDOM_SEED,
            "target_game_count": TARGET_GAME_COUNT,
            "candidate_pool_size": len(candidate_games),
            "selection_criteria": [
                "Variant == Standard",
                "Event contains 'Rated'",
                "Result in ['1-0', '0-1', '1/2-1/2'] and Termination != 'Unterminated'",
                "White and Black are human accounts (no bot keywords)",
                "WhiteElo and BlackElo are valid numeric ratings >= 1000",
                "TimeControl is valid format (e.g. 300+0, 600+0)",
                f"Game length >= {MIN_PLIES} plies",
            ],
        },
        "selected_games_count": len(manifest_games),
        "selected_games": manifest_games,
    }

    with open(OUTPUT_MANIFEST, "w", encoding="utf-8") as out_mf:
        json.dump(manifest, out_mf, indent=2)

    print(f"[+] Saved manifest to {OUTPUT_MANIFEST}")
    print("\n[SUCCESS] Stage 1 & 2 completed cleanly.")


if __name__ == "__main__":
    main()
