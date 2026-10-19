"""MOSAIC EXP-029 Track C — Direct Match Play Suite.

Executes color-balanced paired match games between frozen MOSAIC v1.0.0 and
engine adversaries (Stockfish calibrated depth 3, Dragon calibrated depth 3, Lc0 nodes 30).
Records all games in PGN format with detailed annotations to experiments/exp029/game_results.pgn.
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.pgn
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)


class MosaicPlayer:
    def __init__(self):
        with open("experiments/exp027/implementation_manifest.json", "r", encoding="utf-8") as f:
            impl_cfg = json.load(f)["frozen_selector_parameters"]

        ckpt_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            ckpt_path, SoftMoEMosaicModel, device=torch.device("cpu")
        )
        s1 = StaticHeuristicRanker(**impl_cfg["S1_StaticHeuristic"])
        s2 = ImprovedLearnedRanker(evaluator=self.evaluator, **impl_cfg["S2_ImprovedLearned"])
        self.selector = ConfidenceAwareRanker(
            learned_ranker=s2, heuristic_ranker=s1, **impl_cfg["S3_ConfidenceAware"]
        )
        self.generator = CandidateGenerator(mode=GeneratorMode.G1, candidate_budget=5)

    def select_move(self, board: chess.Board) -> Tuple[chess.Move, Dict[str, Any]]:
        t0 = time.perf_counter()
        leaf = self.evaluator.evaluate(board)
        candidates = self.generator.generate(board, leaf.top_moves)
        cand_ucis = [m.uci() for m in candidates]
        res = self.selector.select(board, cand_ucis)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        move = chess.Move.from_uci(res.selected_move_uci)
        meta = {
            "score": res.selected_score,
            "uncertainty": res.uncertainty_score,
            "latency_ms": lat_ms,
            "candidates": cand_ucis
        }
        return move, meta


def play_match_game(
    game_id: str,
    opening_name: str,
    opening_moves: List[str],
    white_player_name: str,
    black_player_name: str,
    mosaic_player: MosaicPlayer,
    opponent_engine: chess.engine.SimpleEngine,
    opponent_limit: chess.engine.Limit,
    is_mosaic_white: bool,
    max_plies: int = 120
) -> chess.pgn.Game:
    game = chess.pgn.Game()
    game.headers["Event"] = "MOSAIC EXP-029 Hybrid Teacher Stress Test"
    game.headers["Site"] = "Local CPU Host (Dell Inspiron AMD64)"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = game_id
    game.headers["White"] = white_player_name
    game.headers["Black"] = black_player_name
    game.headers["Opening"] = opening_name

    board = chess.Board()
    node = game

    # Play opening moves
    for san in opening_moves:
        m = board.parse_san(san)
        board.push(m)
        node = node.add_variation(m)

    plies = len(opening_moves)
    illegal_moves = 0
    termination_reason = "Normal"

    while not board.is_game_over() and plies < max_plies:
        turn_white = (board.turn == chess.WHITE)
        if (turn_white and is_mosaic_white) or (not turn_white and not is_mosaic_white):
            # MOSAIC turn
            m, meta = mosaic_player.select_move(board)
            if m not in board.legal_moves:
                illegal_moves += 1
                termination_reason = f"Illegal move attempted by MOSAIC: {m}"
                break
            comment = f"[%eval {meta['score']:.2f}] [%clk {meta['latency_ms']:.1f}ms]"
        else:
            # Opponent engine turn
            res = opponent_engine.play(board, opponent_limit)
            m = res.move
            if m not in board.legal_moves:
                illegal_moves += 1
                termination_reason = f"Illegal move attempted by opponent: {m}"
                break
            comment = "[%opp_move]"

        board.push(m)
        node = node.add_variation(m)
        node.comment = comment
        plies += 1

    result_str = board.result(claim_draw=True)
    if plies >= max_plies and result_str == "*":
        result_str = "1/2-1/2"
        termination_reason = "Adjudicated draw (Max ply limit reached)"

    game.headers["Result"] = result_str
    game.headers["Termination"] = termination_reason
    game.headers["PlyCount"] = str(plies)
    return game


def run_track_c_matches():
    print("\nExecuting EXP-029 Track C: Direct Match Play against Teacher Panel...", flush=True)
    mosaic = MosaicPlayer()

    # Opponent engines
    sf_engine = chess.engine.SimpleEngine.popen_uci("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    dr_engine = chess.engine.SimpleEngine.popen_uci("runtime/engines/dragon/dragon-3.3-64bit.exe")
    lc_engine = chess.engine.SimpleEngine.popen_uci([
        "runtime/engines/lc0_cpu/lc0.exe",
        "--weights=runtime/engines/lc0_cpu/791556.pb.gz"
    ])

    opponents = [
        ("Stockfish_19_d3", sf_engine, chess.engine.Limit(depth=3)),
        ("Dragon_3.3_d3", dr_engine, chess.engine.Limit(depth=3)),
        ("Lc0_CPU_n30", lc_engine, chess.engine.Limit(nodes=30))
    ]

    openings = [
        ("Giuoco Piano", ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5"]),
        ("Queen's Gambit Declined", ["d4", "d5", "c4", "e6", "Nc3", "Nf6"])
    ]

    all_games = []
    game_idx = 1

    t0_all = time.perf_counter()

    for opp_name, opp_eng, opp_lim in opponents:
        print(f"\n--- Starting 4-Game Match: MOSAIC v1.0.0 vs {opp_name} ---", flush=True)

        for open_name, open_moves in openings:
            # Game A: MOSAIC as White
            g_id = f"G{game_idx:02d}"
            print(f"[{g_id}] MOSAIC (White) vs {opp_name} (Black) [{open_name}]...", end=" ", flush=True)
            game_w = play_match_game(
                game_id=g_id,
                opening_name=open_name,
                opening_moves=open_moves,
                white_player_name="MOSAIC v1.0.0",
                black_player_name=opp_name,
                mosaic_player=mosaic,
                opponent_engine=opp_eng,
                opponent_limit=opp_lim,
                is_mosaic_white=True
            )
            print(f"Result: {game_w.headers['Result']} ({game_w.headers['PlyCount']} plies)", flush=True)
            all_games.append(game_w)
            game_idx += 1

            # Game B: MOSAIC as Black (Color reversal)
            g_id = f"G{game_idx:02d}"
            print(f"[{g_id}] {opp_name} (White) vs MOSAIC (Black) [{open_name}]...", end=" ", flush=True)
            game_b = play_match_game(
                game_id=g_id,
                opening_name=open_name,
                opening_moves=open_moves,
                white_player_name=opp_name,
                black_player_name="MOSAIC v1.0.0",
                mosaic_player=mosaic,
                opponent_engine=opp_eng,
                opponent_limit=opp_lim,
                is_mosaic_white=False
            )
            print(f"Result: {game_b.headers['Result']} ({game_b.headers['PlyCount']} plies)", flush=True)
            all_games.append(game_b)
            game_idx += 1

    # Cleanup engines
    sf_engine.quit()
    dr_engine.quit()
    lc_engine.quit()

    elapsed = time.perf_counter() - t0_all
    print(f"\nAll 12 Match Games completed in {elapsed:.2f} seconds.", flush=True)

    # Save to PGN
    out_pgn_path = Path("experiments/exp029/game_results.pgn")
    with open(out_pgn_path, "w", encoding="utf-8") as f:
        for g in all_games:
            f.write(str(g) + "\n\n")

    print(f"Saved {len(all_games)} games to {out_pgn_path}", flush=True)


if __name__ == "__main__":
    run_track_c_matches()
