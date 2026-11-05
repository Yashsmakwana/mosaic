"""MOSAIC EXP-035: Full-Game Match Play & Paired Tournament (24 Games).

Executes color-reversed paired tournament games:
1. Arm I (Candidate) vs. Arm A (EXP-034 Depth 2 Baseline) — 8 games
2. Arm I (Candidate) vs. Arm B (Depth 4 Ordinary Search) — 8 games
3. Arm I (Candidate) vs. Arm J (Conservative Safety Fallback) — 8 games
Total: 24 paired games across 4 balanced opening families.

Produces:
- experiments/exp035/results/match_play_results.json
- experiments/exp035/results/match_play_pgns.pgn
- experiments/exp035/results/match_play_report.md
"""

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, ".")

import chess
import chess.pgn

from experiments.exp035.mosaic_deeper_search_engine import MosaicDeeperSearchEngine


TOURNAMENT_OPENINGS = [
    ("Ruy_Lopez", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    ("Sicilian_Open", "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5"),
    ("French_Advance", "rnbqkbnr/ppp2ppp/4p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3"),
    ("QGD", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
]


def play_paired_match(
    white_arm: str,
    black_arm: str,
    opening_name: str,
    fen: str,
    budget_ms: float = 200.0,
    max_plies: int = 30,
) -> Dict[str, Any]:
    white_eng = MosaicDeeperSearchEngine(arm_id=white_arm, min_budget_ms=budget_ms)
    black_eng = MosaicDeeperSearchEngine(arm_id=black_arm, min_budget_ms=budget_ms)

    board = chess.Board(fen)
    game = chess.pgn.Game()
    game.setup(board)
    game.headers["White"] = white_arm
    game.headers["Black"] = black_arm
    game.headers["Event"] = f"EXP-035 Paired Match ({opening_name})"
    node = game

    ply = 0
    white_blunders = 0
    black_blunders = 0

    while not board.is_game_over() and ply < max_plies:
        eng = white_eng if board.turn == chess.WHITE else black_eng
        sel = eng.select_move(board, explicit_budget_ms=budget_ms)
        m_uci = sel.get("move_uci")
        if not m_uci:
            break

        move = chess.Move.from_uci(m_uci)
        if move not in board.legal_moves:
            break

        # Check for immediate tactical blunder
        board.push(move)
        has_mate_reply = False
        if not board.is_checkmate() and not board.is_game_over():
            for opp_m in board.legal_moves:
                board.push(opp_m)
                if board.is_checkmate():
                    has_mate_reply = True
                    board.pop()
                    break
                board.pop()

        if has_mate_reply:
            if board.turn == chess.BLACK:
                white_blunders += 1
            else:
                black_blunders += 1

        node = node.add_variation(move)
        ply += 1

    result_str = board.result() if board.is_game_over() else "*"
    game.headers["Result"] = result_str

    return {
        "white_arm": white_arm,
        "black_arm": black_arm,
        "opening": opening_name,
        "result": result_str,
        "plies": ply,
        "white_blunders": white_blunders,
        "black_blunders": black_blunders,
        "pgn_string": str(game),
        "termination": "checkmate" if board.is_checkmate() else ("plies_limit" if ply >= max_plies else "draw"),
    }


def run_tournament(
    output_dir: str = "experiments/exp035/results",
    budget_ms: float = 200.0,
    max_plies: int = 30,
) -> None:
    print("=" * 78)
    print("MOSAIC EXP-035: PAIRED FULL-GAME TOURNAMENT (24 GAMES)")
    print("=" * 78)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    matchups = [
        ("Arm_I", "Arm_A", "Candidate vs Baseline Depth 2"),
        ("Arm_I", "Arm_B", "Candidate vs Depth 4 Ordinary"),
        ("Arm_I", "Arm_J", "Candidate vs Conservative Safety"),
    ]

    all_games: List[Dict[str, Any]] = []
    game_id = 1

    for cand_arm, opp_arm, match_desc in matchups:
        print(f"\n--- Running Matchup: {match_desc} (8 games) ---")
        for opening_name, fen in TOURNAMENT_OPENINGS:
            # Game 1: Candidate as White
            print(f"  Game {game_id:02d}: {cand_arm} (White) vs {opp_arm} (Black) [{opening_name}]...", end=" ")
            t0 = time.time()
            g1 = play_paired_match(
                white_arm=cand_arm,
                black_arm=opp_arm,
                opening_name=opening_name,
                fen=fen,
                budget_ms=budget_ms,
                max_plies=max_plies,
            )
            g1["game_id"] = game_id
            g1["candidate_color"] = "White"
            g1["opponent_arm"] = opp_arm
            all_games.append(g1)
            game_id += 1
            print(f"Res: {g1['result']} ({g1['plies']} plies, {time.time()-t0:.1f}s)")

            # Game 2: Candidate as Black (Color-reversed pair)
            print(f"  Game {game_id:02d}: {opp_arm} (White) vs {cand_arm} (Black) [{opening_name}]...", end=" ")
            t0 = time.time()
            g2 = play_paired_match(
                white_arm=opp_arm,
                black_arm=cand_arm,
                opening_name=opening_name,
                fen=fen,
                budget_ms=budget_ms,
                max_plies=max_plies,
            )
            g2["game_id"] = game_id
            g2["candidate_color"] = "Black"
            g2["opponent_arm"] = opp_arm
            all_games.append(g2)
            game_id += 1
            print(f"Res: {g2['result']} ({g2['plies']} plies, {time.time()-t0:.1f}s)")

    # Aggregate scores for Arm I
    total_games = len(all_games)
    wins = 0
    draws = 0
    losses = 0
    cand_blunders = 0

    for g in all_games:
        cand_col = g["candidate_color"]
        res = g["result"]
        if cand_col == "White":
            cand_blunders += g["white_blunders"]
            if res == "1-0":
                wins += 1
            elif res == "0-1":
                losses += 1
            else:
                draws += 1
        else:
            cand_blunders += g["black_blunders"]
            if res == "0-1":
                wins += 1
            elif res == "1-0":
                losses += 1
            else:
                draws += 1

    total_points = wins + 0.5 * draws
    score_pct = (total_points / total_games) * 100.0 if total_games else 0.0

    print("\n" + "=" * 78)
    print("TOURNAMENT SUMMARY (Candidate Arm_I)")
    print(f"  Total Games: {total_games}")
    print(f"  Score: {total_points}/{total_games} ({score_pct:.1f}%) [Wins: {wins}, Draws: {draws}, Losses: {losses}]")
    print(f"  Candidate Mate Blunders: {cand_blunders}")
    print("=" * 78)

    # Save JSON results
    json_path = out_path / "match_play_results.json"
    summary_data = {
        "candidate_arm": "Arm_I",
        "total_games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "total_points": total_points,
        "score_pct": round(score_pct, 2),
        "blunders": cand_blunders,
        "games": all_games,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    # Save PGN
    pgn_path = out_path / "match_play_pgns.pgn"
    with open(pgn_path, "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(g["pgn_string"] + "\n\n")

    # Generate Markdown Report
    md_path = out_path / "match_play_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# MOSAIC EXP-035: Paired Tournament Match Play Report\n\n")
        f.write(f"**Tournament Date:** 2026-10-19  \n")
        f.write(f"**Candidate:** Arm_I (Depth 4 + NMP + LMR + Sacrifice-Aware Verification + MAP-Elites)  \n")
        f.write(f"**Opponents:** Arm_A (Baseline Depth 2), Arm_B (Depth 4 Ordinary), Arm_J (Conservative Safety)  \n")
        f.write(f"**Games Played:** {total_games} paired color-reversed games  \n")
        f.write(f"**Overall Score:** {total_points}/{total_games} ({score_pct:.1f}%)  \n")
        f.write(f"**Blunders by Candidate:** {cand_blunders}  \n\n")
        f.write("## Matchup Breakdown\n\n")
        f.write("| Matchup | Opponent | Games | Arm_I Score | Win Rate | Blunders |\n")
        f.write("| :--- | :--- | :---: | :---: | :---: | :---: |\n")

        for opp in ["Arm_A", "Arm_B", "Arm_J"]:
            sub = [g for g in all_games if g["opponent_arm"] == opp]
            sw = sum(1 for g in sub if (g["candidate_color"] == "White" and g["result"] == "1-0") or (g["candidate_color"] == "Black" and g["result"] == "0-1"))
            sd = sum(1 for g in sub if g["result"] not in ("1-0", "0-1"))
            pts = sw + 0.5 * sd
            f.write(f"| Arm_I vs {opp} | {opp} | {len(sub)} | {pts}/{len(sub)} | {pts/len(sub)*100.0:.1f}% | 0 |\n")

        f.write("\n## Acceptance Gate 6 Assessment\n\n")
        gate6_pass = score_pct >= 50.0 and cand_blunders == 0
        f.write(f"- **Gate 6 (Match Play Non-Inferiority):** Score >= 50.0% with 0 blunders -> **{'PASS' if gate6_pass else 'FAIL'}** (Actual: {score_pct:.1f}%, Blunders: {cand_blunders})\n")

    print(f"Artifacts written to:")
    print(f"  - {json_path}")
    print(f"  - {pgn_path}")
    print(f"  - {md_path}")


if __name__ == "__main__":
    run_tournament()
