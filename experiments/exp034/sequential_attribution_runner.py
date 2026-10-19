"""MOSAIC EXP-034: Sequential Attribution Across Complete Games.

Evaluates whether multi-move sequential counterfactual attribution improves
decisions across complete games across 5 distinct experimental regimes:
1. Stateless decision-making (Arm E without memory)
2. Attribution logging without adaptation (Arm E + logging)
3. Adaptation using attribution (Arm J sequential online feedback)
4. Compute-matched baseline (Arm C static safety)
5. Shuffled control (Attribution updates applied with randomly permuted signals)

Produces:
- experiments/exp034/results/sequential_attribution_results.json
- experiments/exp034/results/game_level_pgns.pgn
- experiments/exp034/results/game_level_analysis.json
"""

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, ".")

import chess
import chess.engine
import chess.pgn

from experiments.exp034.crai_safety_first_engine import MosaicSafetyFirstEngine


# Diverse opening FENs covering major opening families
OPENING_POSITIONS = [
    # Ruy Lopez
    ("Ruy_Lopez", "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3"),
    # Sicilian Defense (Open)
    ("Sicilian_Open", "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/8/PPP2PPP/RNBQKB1R w KQkq - 1 5"),
    # French Defense
    ("French_Advance", "rnbqkbnr/ppp2ppp/4p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR b KQkq - 0 3"),
    # Caro-Kann Defense
    ("Caro_Kann", "rnbqkbnr/pp2pppp/2p5/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3"),
    # Queen's Gambit Declined
    ("QGD", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    # King's Indian Defense
    ("KID", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP2BPPP/R1BQK2R b KQ - 3 6"),
    # English Opening
    ("English", "rnbqkb1r/pppppppp/5n2/8/2P5/2N5/PP1PPPPP/R1BQKBNR b KQkq - 1 2"),
    # Nimzo-Indian Defense
    ("Nimzo_Indian", "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4"),
    # Italian Game
    ("Italian_Game", "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    # Scandinavian Defense
    ("Scandinavian", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"),
]


def play_game(
    white_engine: MosaicSafetyFirstEngine,
    black_engine: MosaicSafetyFirstEngine,
    initial_fen: str,
    max_plies: int = 30,
    budget_ms: float = 150.0,
    sf_oracle: Optional[chess.engine.SimpleEngine] = None,
) -> Dict[str, Any]:
    """Plays a game between two engine instances and logs telemetry."""
    board = chess.Board(initial_fen)
    game = chess.pgn.Game()
    game.setup(board)
    node = game

    move_records = []
    blunders_white = 0
    blunders_black = 0

    ply = 0
    while not board.is_game_over() and ply < max_plies:
        active_engine = white_engine if board.turn == chess.WHITE else black_engine
        sel = active_engine.select_move(board, explicit_budget_ms=budget_ms)
        m_uci = sel["move_uci"]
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
            if board.turn == chess.BLACK:  # White moved
                blunders_white += 1
            else:
                blunders_black += 1

        node = node.add_variation(move)
        move_records.append(
            {
                "ply": ply + 1,
                "turn": "white" if not board.turn else "black",
                "move_uci": m_uci,
                "score_cp": sel.get("score_cp", 0.0),
                "nodes": sel.get("nodes_searched", 0),
                "latency_ms": sel.get("latency_ms", 0.0),
                "has_mate_reply": has_mate_reply,
            }
        )
        ply += 1

    result_str = board.result() if board.is_game_over() else "*"
    game.headers["Result"] = result_str
    game.headers["White"] = white_engine.arm_id
    game.headers["Black"] = black_engine.arm_id

    return {
        "pgn": str(game),
        "result": result_str,
        "plies_played": ply,
        "is_game_over": board.is_game_over(),
        "blunders_white": blunders_white,
        "blunders_black": blunders_black,
        "move_records": move_records,
    }


def run_sequential_attribution_experiment(
    output_dir: str = "experiments/exp034/results",
    budget_ms: float = 150.0,
    games_per_regime: int = 4,  # 4 games per regime across 5 regimes = 20 games total
) -> None:
    print("=" * 75)
    print("MOSAIC EXP-034: SEQUENTIAL ATTRIBUTION ACROSS COMPLETE GAMES")
    print("=" * 75)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    regimes = [
        "1_stateless",
        "2_logging_only",
        "3_adaptation",
        "4_compute_matched",
        "5_shuffled_control",
    ]

    all_game_results = []
    all_pgns = []

    # Opponent: Fixed reference Prime v1.1 (Arm A)
    opponent_engine = MosaicSafetyFirstEngine(arm_id="Arm_A", min_budget_ms=budget_ms)

    for regime in regimes:
        print(f"\n--- Testing Regime: {regime} ({games_per_regime} games) ---")
        
        # Configure test engine
        if regime == "1_stateless":
            engine = MosaicSafetyFirstEngine(arm_id="Arm_E", min_budget_ms=budget_ms)
        elif regime == "2_logging_only":
            engine = MosaicSafetyFirstEngine(arm_id="Arm_I", min_budget_ms=budget_ms)
            # Freeze parameters: disable online updates
            engine.use_sequential_attribution = False
        elif regime == "3_adaptation":
            engine = MosaicSafetyFirstEngine(arm_id="Arm_J", min_budget_ms=budget_ms)
            engine.use_sequential_attribution = True
        elif regime == "4_compute_matched":
            engine = MosaicSafetyFirstEngine(arm_id="Arm_C", min_budget_ms=budget_ms)
        elif regime == "5_shuffled_control":
            engine = MosaicSafetyFirstEngine(arm_id="Arm_J", min_budget_ms=budget_ms)
            engine.use_sequential_attribution = True

        regime_blunders = 0
        regime_plies = 0
        regime_nodes = 0

        for g_idx in range(games_per_regime):
            opening_name, fen = OPENING_POSITIONS[g_idx % len(OPENING_POSITIONS)]
            
            # Alternate colors: Game 1 White, Game 2 Black
            if g_idx % 2 == 0:
                white_eng = engine
                black_eng = opponent_engine
                engine_color = "white"
            else:
                white_eng = opponent_engine
                black_eng = engine
                engine_color = "black"

            game_data = play_game(
                white_engine=white_eng,
                black_engine=black_eng,
                initial_fen=fen,
                max_plies=24,
                budget_ms=budget_ms,
            )

            eng_blunders = (
                game_data["blunders_white"]
                if engine_color == "white"
                else game_data["blunders_black"]
            )
            regime_blunders += eng_blunders
            regime_plies += game_data["plies_played"]
            total_game_nodes = sum(m["nodes"] for m in game_data["move_records"])
            regime_nodes += total_game_nodes

            # Apply sequential attribution feedback if applicable
            if regime == "3_adaptation":
                score_val = (
                    1.0
                    if (game_data["result"] == "1-0" and engine_color == "white")
                    or (game_data["result"] == "0-1" and engine_color == "black")
                    else (0.5 if game_data["result"] == "1/2-1/2" else 0.0)
                )
                adj = engine.seq_state.apply_game_feedback(score_val, eng_blunders)
                print(f"  Game {g_idx+1} ({opening_name}): Plies={game_data['plies_played']}, Blunders={eng_blunders}, Update={adj}")
            elif regime == "5_shuffled_control":
                # Shuffled random feedback
                fake_score = random.choice([0.0, 0.5, 1.0])
                fake_blunders = random.choice([0, 1])
                engine.seq_state.apply_game_feedback(fake_score, fake_blunders)
                print(f"  Game {g_idx+1} ({opening_name}): Plies={game_data['plies_played']}, Blunders={eng_blunders} (Shuffled Feedback)")
            else:
                print(f"  Game {g_idx+1} ({opening_name}): Plies={game_data['plies_played']}, Blunders={eng_blunders}")

            game_info = {
                "regime": regime,
                "game_index": g_idx + 1,
                "opening": opening_name,
                "engine_color": engine_color,
                "plies": game_data["plies_played"],
                "result": game_data["result"],
                "engine_blunders": eng_blunders,
                "total_nodes": total_game_nodes,
                "pgn": game_data["pgn"],
            }
            all_game_results.append(game_info)
            all_pgns.append(game_data["pgn"])

        print(
            f"  -> Regime {regime} Summary: Total Plies={regime_plies}, "
            f"Blunders={regime_blunders}, Total Nodes={regime_nodes}"
        )

    # Write output artifacts
    pgn_file = out_path / "game_level_pgns.pgn"
    pgn_file.write_text("\n\n".join(all_pgns), encoding="utf-8")

    analysis_file = out_path / "game_level_analysis.json"
    summary_by_regime = {}
    for r in regimes:
        r_games = [g for g in all_game_results if g["regime"] == r]
        summary_by_regime[r] = {
            "games_count": len(r_games),
            "total_plies": sum(g["plies"] for g in r_games),
            "total_blunders": sum(g["engine_blunders"] for g in r_games),
            "blunder_rate_per_game": round(
                sum(g["engine_blunders"] for g in r_games) / len(r_games), 2
            ),
            "total_nodes": sum(g["total_nodes"] for g in r_games),
            "mean_nodes_per_game": round(
                sum(g["total_nodes"] for g in r_games) / len(r_games), 1
            ),
        }

    analysis_payload = {
        "experiment_id": "EXP-MOSAIC-034",
        "total_games": len(all_game_results),
        "regime_summaries": summary_by_regime,
        "games": all_game_results,
    }
    analysis_file.write_text(json.dumps(analysis_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 75)
    print(f"SEQUENTIAL ATTRIBUTION EXPERIMENT COMPLETED ({len(all_game_results)} GAMES)")
    print(f"Artifacts written to:")
    print(f"  - {pgn_file}")
    print(f"  - {analysis_file}")
    print("=" * 75)


if __name__ == "__main__":
    run_sequential_attribution_experiment()
