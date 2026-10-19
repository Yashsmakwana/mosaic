"""MOSAIC EXP-031: Playing Strength & Paired Head-to-Head Match Play.

Runs 16 paired, color-reversed games between MOSAIC Prime v1.0.0 and Frozen MOSAIC v1.0.0
across 8 distinct opening positions to measure head-to-head playing strength, win/draw/loss rates,
game length, illegal moves, and tactical durability.
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.pgn

# Ensure src is on python path
sys.path.insert(0, str(Path("src").resolve()))
from mosaic.prime.evaluator import PrimeNeuralEvaluator
from mosaic.prime.prime_engine import MosaicPrimeEngine

PGN_OUTPUT = Path("experiments/exp031/matches/prime_vs_v1_matches.pgn")
CSV_OUTPUT = Path("experiments/exp031/match_results.csv")

OPENING_POSITIONS = [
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
    v1_evaluator: PrimeNeuralEvaluator,
    max_moves: int = 80,
) -> Dict[str, Any]:
    board = chess.Board(fen)
    game = chess.pgn.Game()
    game.headers["Event"] = "MOSAIC EXP-031 Paired Verification Match"
    game.headers["Site"] = "Windows Laptop Benchmark"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = str(game_id)
    game.headers["White"] = "MOSAIC Prime v1.0.0" if white_is_prime else "Frozen MOSAIC v1.0.0"
    game.headers["Black"] = "Frozen MOSAIC v1.0.0" if white_is_prime else "MOSAIC Prime v1.0.0"
    game.headers["SetUp"] = "1"
    game.headers["FEN"] = fen

    node = game
    prime_engine.reset_game()

    moves_played = 0
    t_start = time.perf_counter()

    while not board.is_game_over() and moves_played < max_moves:
        turn = board.turn
        current_is_prime = (turn == chess.WHITE and white_is_prime) or (turn == chess.BLACK and not white_is_prime)

        if current_is_prime:
            prime_engine.sync_history(board, list(board.move_stack))
            dec = prime_engine.select_move(board, explicit_budget_ms=500.0)
            move_uci = dec["move_uci"]
            move = chess.Move.from_uci(move_uci) if move_uci else None
        else:
            # Frozen v1 baseline: top prior move
            priors = v1_evaluator.get_policy_priors(board)
            move = priors[0][0] if priors else list(board.legal_moves)[0]

        if move is None or move not in board.legal_moves:
            # Illegal move / failure
            result_str = "0-1" if turn == chess.WHITE else "1-0"
            game.headers["Result"] = result_str
            return {
                "game_id": game_id,
                "opening": opening_name,
                "white": game.headers["White"],
                "black": game.headers["Black"],
                "result": result_str,
                "winner": "Black" if turn == chess.WHITE else "White",
                "prime_score": 0.0 if current_is_prime else 1.0,
                "moves": moves_played,
                "termination": "Illegal Move / Crash",
                "pgn": str(game),
            }

        board.push(move)
        node = node.add_variation(move)
        moves_played += 1

    # Determine game outcome
    if board.is_checkmate():
        winner = "White" if board.turn == chess.BLACK else "Black"
        res_str = "1-0" if winner == "White" else "0-1"
        term = "Checkmate"
    elif board.is_stalemate():
        winner = "Draw"
        res_str = "1/2-1/2"
        term = "Stalemate"
    elif board.is_insufficient_material():
        winner = "Draw"
        res_str = "1/2-1/2"
        term = "Insufficient Material"
    elif board.can_claim_threefold_repetition():
        winner = "Draw"
        res_str = "1/2-1/2"
        term = "Threefold Repetition"
    elif board.can_claim_fifty_moves():
        winner = "Draw"
        res_str = "1/2-1/2"
        term = "Fifty-Move Rule"
    else:
        winner = "Draw"
        res_str = "1/2-1/2"
        term = f"Move Limit ({max_moves} plies reached)"

    game.headers["Result"] = res_str

    if winner == "Draw":
        prime_pts = 0.5
    elif (winner == "White" and white_is_prime) or (winner == "Black" and not white_is_prime):
        prime_pts = 1.0
    else:
        prime_pts = 0.0

    return {
        "game_id": game_id,
        "opening": opening_name,
        "white": game.headers["White"],
        "black": game.headers["Black"],
        "result": res_str,
        "winner": winner,
        "prime_score": prime_pts,
        "moves": moves_played,
        "termination": term,
        "pgn": str(game),
    }


def run_matches():
    print("=" * 60)
    print("MOSAIC EXP-031: PAIRED HEAD-TO-HEAD MATCH TEST")
    print("=" * 60)

    prime = MosaicPrimeEngine.load_default(
        base_dir=Path("releases/mosaic-v1.0.0"),
        min_budget_ms=400.0,
        max_budget_ms=1000.0,
    )
    v1_eval = PrimeNeuralEvaluator.from_checkpoint(Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt"))

    matches: List[Dict[str, Any]] = []
    game_idx = 1

    # 8 openings x 2 colors = 16 paired games
    for op_name, fen in OPENING_POSITIONS:
        # Game 1: Prime is White
        print(f"Playing Match {game_idx}/16: {op_name} (Prime as White)...")
        res1 = play_game(game_idx, op_name, fen, True, prime, v1_eval)
        matches.append(res1)
        print(f"  Result: {res1['result']} ({res1['termination']}, {res1['moves']} plies)")
        game_idx += 1

        # Game 2: Prime is Black (Color reversal on identical opening)
        print(f"Playing Match {game_idx}/16: {op_name} (Prime as Black)...")
        res2 = play_game(game_idx, op_name, fen, False, prime, v1_eval)
        matches.append(res2)
        print(f"  Result: {res2['result']} ({res2['termination']}, {res2['moves']} plies)")
        game_idx += 1

    # Save PGN
    with open(PGN_OUTPUT, "w", encoding="utf-8") as f:
        for m in matches:
            f.write(m["pgn"] + "\n\n")
    print(f"\nSaved all match PGNs to {PGN_OUTPUT}")

    # Write CSV
    with open(CSV_OUTPUT, "w", newline="", encoding="utf-8") as f:
        fields = ["game_id", "opening", "white", "black", "result", "winner", "prime_score", "moves", "termination"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for m in matches:
            row = {k: m[k] for k in fields}
            writer.writerow(row)
    print(f"Saved match results table to {CSV_OUTPUT}")

    # Summary
    total_games = len(matches)
    prime_total_pts = sum(m["prime_score"] for m in matches)
    prime_wins = sum(1 for m in matches if m["prime_score"] == 1.0)
    prime_draws = sum(1 for m in matches if m["prime_score"] == 0.5)
    prime_losses = sum(1 for m in matches if m["prime_score"] == 0.0)

    print("\n" + "=" * 60)
    print("MATCH RESULTS SUMMARY (MOSAIC Prime vs Frozen v1.0.0):")
    print(f"  Total Games: {total_games}")
    print(f"  Prime Score: {prime_total_pts}/{total_games} ({prime_total_pts/total_games*100:.1f}%)")
    print(f"  Record: +{prime_wins} ={prime_draws} -{prime_losses}")
    print("=" * 60)


if __name__ == "__main__":
    run_matches()
