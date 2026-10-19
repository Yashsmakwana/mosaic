"""MOSAIC EXP-032: Paired Head-to-Head Match Play (Prime v1.1 vs Frozen v1.0.0).

Runs 16 paired, color-reversed games between:
- MOSAIC Prime v1.1 Candidate
- Frozen MOSAIC v1.0.0 Baseline

Across 8 canonical openings (2 games per opening: White / Black reversed).
Outputs:
- experiments/exp032/matches/paired_match_results.csv
- experiments/exp032/matches/prime_vs_v1_matches.pgn
- experiments/exp032/matches/game_001.pgn ... game_016.pgn
- experiments/exp032/match_summary.json
"""

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional

import chess
import chess.pgn

sys.path.insert(0, str(Path("releases/mosaic-v1.0.0/src").resolve()))
from mosaic_v1_engine import MosaicEngine
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.prime_engine import MosaicPrimeEngine

MATCHES_DIR = Path("experiments/exp032/matches")
PGN_ALL = MATCHES_DIR / "prime_vs_v1_matches.pgn"
CSV_SUMMARY = MATCHES_DIR / "paired_match_results.csv"
JSON_SUMMARY = Path("experiments/exp032/match_summary.json")

OPENINGS = [
    ("Italian Game", "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("Ruy Lopez", "r1bqkbnr/1ppp1ppp/p1n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"),
    ("Sicilian Defense", "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2"),
    ("Queen's Gambit", "rnbqkb1r/ppp1pppp/5n2/2pp4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 2 4"),
    ("French Defense", "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ("Caro-Kann", "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
    ("King's Indian", "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3"),
    ("English Opening", "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq c3 0 1"),
]


def play_game(
    game_id: int,
    opening_name: str,
    fen: str,
    white_is_prime: bool,
    prime_engine: MosaicPrimeEngine,
    v1_engine: MosaicEngine,
    max_plies: int = 80,
) -> Dict[str, Any]:
    board = chess.Board(fen)
    game = chess.pgn.Game()
    game.headers["Event"] = "MOSAIC EXP-032 Paired Head-to-Head Verification Match"
    game.headers["Site"] = "Windows Laptop Benchmark"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = str(game_id)
    game.headers["White"] = "MOSAIC Prime v1.1" if white_is_prime else "Frozen MOSAIC v1.0.0"
    game.headers["Black"] = "Frozen MOSAIC v1.0.0" if white_is_prime else "MOSAIC Prime v1.1"
    game.headers["SetUp"] = "1"
    game.headers["FEN"] = fen

    node = game
    prime_engine.reset_game()

    moves_played = 0
    t_start = time.perf_counter()
    illegal_moves = 0

    while not board.is_game_over() and moves_played < max_plies:
        turn = board.turn
        current_is_prime = (turn == chess.WHITE and white_is_prime) or (turn == chess.BLACK and not white_is_prime)

        if current_is_prime:
            prime_engine.sync_history(board, list(board.move_stack))
            dec = prime_engine.select_move(board, explicit_budget_ms=500.0)
            m = chess.Move.from_uci(dec["move_uci"])
        else:
            v1_res = v1_engine.select_move(board)
            m = chess.Move.from_uci(v1_res["move_uci"])

        if m not in board.legal_moves:
            illegal_moves += 1
            print(f"Illegal move detected in Game {game_id} by {'Prime' if current_is_prime else 'v1'}: {m}")
            # Fallback to first legal move
            m = next(iter(board.legal_moves))

        node = node.add_variation(m)
        board.push(m)
        moves_played += 1

    duration = time.perf_counter() - t_start

    # Determine termination and result
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        result_str = "1-0" if winner == "White" else "0-1"
        reason = "checkmate"
    elif board.is_stalemate():
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "stalemate"
    elif board.is_insufficient_material():
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "insufficient_material"
    elif board.can_claim_threefold_repetition():
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "threefold_repetition"
    elif board.can_claim_fifty_moves():
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "fifty_moves"
    elif moves_played >= max_plies:
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "max_plies_limit"
    else:
        winner = "Draw"
        result_str = "1/2-1/2"
        reason = "adjudicated_draw"

    game.headers["Result"] = result_str
    game.headers["Termination"] = reason

    # Save individual game PGN
    indiv_pgn_file = MATCHES_DIR / f"game_{game_id:03d}.pgn"
    with open(indiv_pgn_file, "w", encoding="utf-8") as f:
        print(game, file=f, end="\n\n")

    # Prime outcome from Prime's perspective: 1.0 (Win), 0.5 (Draw), 0.0 (Loss)
    prime_won = (winner == "White" and white_is_prime) or (winner == "Black" and not white_is_prime)
    prime_lost = (winner == "Black" and white_is_prime) or (winner == "White" and not white_is_prime)

    if prime_won:
        prime_score = 1.0
        prime_outcome = "WIN"
    elif prime_lost:
        prime_score = 0.0
        prime_outcome = "LOSS"
    else:
        prime_score = 0.5
        prime_outcome = "DRAW"

    return {
        "game_id": game_id,
        "opening": opening_name,
        "fen": fen,
        "white": game.headers["White"],
        "black": game.headers["Black"],
        "white_is_prime": white_is_prime,
        "result": result_str,
        "winner": winner,
        "reason": reason,
        "moves_played": moves_played,
        "duration_seconds": round(duration, 1),
        "illegal_moves": illegal_moves,
        "prime_outcome": prime_outcome,
        "prime_score": prime_score,
        "pgn_text": str(game),
    }


def run_matches():
    print("=" * 60)
    print("MOSAIC EXP-032: PAIRED HEAD-TO-HEAD MATCH PLAY (PRIME v1.1 vs v1.0.0)")
    print("=" * 60)

    MATCHES_DIR.mkdir(parents=True, exist_ok=True)

    print("Initializing engines...")
    v1_engine = MosaicEngine.load_default(base_dir=Path("releases/mosaic-v1.0.0"))
    prime_eval = PrimeNeuralEvaluator.from_checkpoint(
        "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
        neural_weight_cp=100.0,
    )
    prime_engine = MosaicPrimeEngine(
        evaluator=prime_eval,
        min_budget_ms=100.0,
        max_budget_ms=1000.0,
        creative_mode="competitive",
    )
    print("Engines initialized successfully.")

    games_records: List[Dict[str, Any]] = []
    game_id = 1

    for opening_name, fen in OPENINGS:
        # Game A: Prime as White
        print(f"\nGame {game_id:2d}: {opening_name} | White: Prime v1.1 vs Black: v1.0.0...")
        res_a = play_game(game_id, opening_name, fen, white_is_prime=True, prime_engine=prime_engine, v1_engine=v1_engine)
        games_records.append(res_a)
        print(f"  Result: {res_a['result']} ({res_a['reason']}, {res_a['moves_played']} plies) -> Prime: {res_a['prime_outcome']}")
        game_id += 1

        # Game B: Prime as Black
        print(f"Game {game_id:2d}: {opening_name} | White: v1.0.0 vs Black: Prime v1.1...")
        res_b = play_game(game_id, opening_name, fen, white_is_prime=False, prime_engine=prime_engine, v1_engine=v1_engine)
        games_records.append(res_b)
        print(f"  Result: {res_b['result']} ({res_b['reason']}, {res_b['moves_played']} plies) -> Prime: {res_b['prime_outcome']}")
        game_id += 1

    # Save combined PGN
    with open(PGN_ALL, "w", encoding="utf-8") as f:
        for g in games_records:
            f.write(g["pgn_text"] + "\n\n")

    # Save CSV
    with open(CSV_SUMMARY, "w", newline="", encoding="utf-8") as f:
        fields = [
            "game_id",
            "opening",
            "white",
            "black",
            "white_is_prime",
            "result",
            "winner",
            "reason",
            "moves_played",
            "duration_seconds",
            "illegal_moves",
            "prime_outcome",
            "prime_score",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in games_records:
            row = {k: r[k] for k in fields}
            writer.writerow(row)

    # Compute aggregate match statistics
    total_games = len(games_records)
    prime_wins = sum(1 for g in games_records if g["prime_outcome"] == "WIN")
    draws = sum(1 for g in games_records if g["prime_outcome"] == "DRAW")
    prime_losses = sum(1 for g in games_records if g["prime_outcome"] == "LOSS")
    prime_total_score = sum(g["prime_score"] for g in games_records)
    win_rate_pct = round(prime_total_score / total_games * 100.0, 2)
    total_illegal = sum(g["illegal_moves"] for g in games_records)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_games": total_games,
        "prime_record": f"+{prime_wins} ={draws} -{prime_losses}",
        "prime_wins": prime_wins,
        "draws": draws,
        "prime_losses": prime_losses,
        "prime_total_points": prime_total_score,
        "prime_score_pct": win_rate_pct,
        "illegal_moves_count": total_illegal,
        "games": [{k: v for k, v in g.items() if k != "pgn_text"} for g in games_records],
    }

    with open(JSON_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("MATCH PLAY SUMMARY")
    print("=" * 60)
    print(f"Total Games: {total_games}")
    print(f"Prime v1.1 Record: +{prime_wins} ={draws} -{prime_losses}")
    print(f"Prime Score: {prime_total_score}/{total_games} ({win_rate_pct}%)")
    print(f"Illegal Moves: {total_illegal}")
    print(f"Combined PGN: {PGN_ALL}")
    print(f"Results CSV: {CSV_SUMMARY}")


if __name__ == "__main__":
    run_matches()
