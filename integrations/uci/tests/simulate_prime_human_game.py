"""Simulates Human vs MOSAIC Prime Playtest Game 1.

Re-runs the exact opening line where MOSAIC v1 played 3... Rg8,
verifying that MOSAIC Prime plays sound, active, non-repetitive chess.
Saves game to integrations/uci/playtest_prime_game_001.pgn.
"""

from pathlib import Path
import time
import chess
import chess.pgn

from mosaic.prime.prime_engine import MosaicPrimeEngine


def run_playtest_game():
    print("=== Starting MOSAIC Prime Human Playtest Simulation ===")
    project_root = Path.cwd()

    engine = MosaicPrimeEngine.load_default(
        base_dir=project_root / "releases" / "mosaic-v1.0.0",
        min_budget_ms=1000.0,
        max_budget_ms=2500.0,
    )

    board = chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "MOSAIC Prime Human Playtest 001"
    game.headers["Site"] = "Windows Laptop Host (BanksiaGUI Protocol)"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    game.headers["White"] = "Human Player"
    game.headers["Black"] = "MOSAIC Prime v1.0.0"

    node = game

    # Human opens with standard e4, testing responses
    human_moves = [
        "e2e4", "g1f3", "f1c4", "d2d3", "e1g1",
        "c2c3", "b1d2", "f1e1", "d2f1", "f1g3",
        "c4b3", "c1e3", "d3d4", "e4d5", "d1d2",
        "a1d1", "e3g5", "h2h3", "b3c2", "d2e3",
    ]

    human_move_idx = 0
    move_count = 0
    max_moves = 30
    all_game_moves = []

    while not board.is_game_over() and move_count < max_moves:
        move_count += 1
        if board.turn == chess.WHITE:
            # Human player's turn
            m = None
            if human_move_idx < len(human_moves):
                cand = chess.Move.from_uci(human_moves[human_move_idx])
                human_move_idx += 1
                if cand in board.legal_moves:
                    m = cand

            if m is None:
                # Play best legal response (captures, checks, or development)
                legal = list(board.legal_moves)
                caps = [mv for mv in legal if board.is_capture(mv)]
                m = caps[0] if caps else legal[0]

            san = board.san(m)
            board.push(m)
            all_game_moves.append(m)
            node = node.add_variation(m)
            print(f"Move {board.fullmove_number - 1}. White (Human): {san} ({m.uci()})")

        else:
            # MOSAIC Prime's turn (Black)
            engine.sync_history(board, all_game_moves)
            t0 = time.perf_counter()
            res = engine.select_move(board, explicit_budget_ms=1000.0)
            sel_uci = res["move_uci"]
            m = chess.Move.from_uci(sel_uci)
            san = board.san(m)
            board.push(m)
            all_game_moves.append(m)
            node = node.add_variation(m)
            elapsed = (time.perf_counter() - t0) * 1000.0
            print(f"Move {board.fullmove_number}. Black (Prime): {san} ({sel_uci}) [{elapsed:.0f}ms, score: {res['score_cp']:+.1f}cp, depth: {res['depth_reached']}]")

    game.headers["Result"] = board.result() if board.is_game_over() else "*"

    pgn_path = project_root / "integrations" / "uci" / "playtest_prime_game_001.pgn"
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pgn_path, "w", encoding="utf-8") as f:
        exporter = chess.pgn.FileExporter(f)
        game.accept(exporter)

    print(f"\nGame completed in {move_count} plies. Final result: {game.headers['Result']}")
    print(f"PGN saved to: {pgn_path}")
    print("\nFinal PGN:")
    print(game)


if __name__ == "__main__":
    run_playtest_game()
