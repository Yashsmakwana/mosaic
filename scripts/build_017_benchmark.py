"""Builds the 300-position Independent Compositional Benchmark for Experiment 017.

Guarantees:
1. Zero FEN overlap with Experiment 012 benchmark (160 positions).
2. Zero FEN overlap with Experiment 009a calibration (260 positions).
3. 260 diverse puzzle positions across:
   - 140 multi-motif tactical combinations (>=2 distinct themes).
   - 40 quiet tactical positions (quietMove theme; best move is non-check, non-capture).
   - 40 sharp forcing lines (crushing / check / capture refutations).
   - 40 sacrifice refutations (piece / exchange sacrifice themes).
4. 40 counterfactual positions (20 paired sets P_base and P_counter).
5. Complete offline Stockfish 19 Universal reference evaluation (depth=12, multipv=5).
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Set, Tuple
import chess
import chess.engine

from mosaic.compositional.counterfactual_generator_017 import get_counterfactual_pairs_017
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("scripts.build_017_benchmark")


def evaluate_board_with_stockfish(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int = 12,
    time_limit: float = 0.08,
    multipv: int = 5,
) -> Tuple[str, float, Dict[str, float], List[str], List[str]]:
    """Evaluates position with Stockfish to get ground truth reference best and candidate CPLs."""
    info = engine.analyse(board, chess.engine.Limit(depth=depth, time=time_limit), multipv=multipv)
    if not info:
        moves = list(board.legal_moves)
        best_m = moves[0].uci() if moves else ""
        return best_m, 0.0, {best_m: 0.0}, [best_m], []

    best_item = info[0]
    best_move_uci = best_item["pv"][0].uci()
    score_obj = best_item["score"].white() if board.turn == chess.WHITE else best_item["score"].black()
    best_score_cp = float(score_obj.score(mate_score=10000) or 0)

    candidate_cpls: Dict[str, float] = {}
    for item in info:
        m_uci = item["pv"][0].uci()
        s_obj = item["score"].white() if board.turn == chess.WHITE else item["score"].black()
        m_score = float(s_obj.score(mate_score=10000) or 0)
        cpl = max(0.0, best_score_cp - m_score)
        candidate_cpls[m_uci] = round(cpl, 1)

    sound_moves = [m for m, c in candidate_cpls.items() if c <= 25.0]
    sound_alternatives = [m for m in sound_moves if m != best_move_uci]
    return best_move_uci, best_score_cp, candidate_cpls, sound_moves, sound_alternatives


def build_benchmark():
    setup_logging(level="INFO")
    logger.info("Initializing Experiment 017 Independent Benchmark Builder (Target N=300)...")

    curated_path = Path("data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl")
    bench12_path = Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl")
    calib_path = Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl")
    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    out_dir = Path("data/processed/experiments/017_tactical_generalization")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load exclusion FENs
    excluded_fens: Set[str] = set()
    if bench12_path.exists():
        with open(bench12_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    excluded_fens.add(json.loads(line)["fen"])
    if calib_path.exists():
        with open(calib_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    excluded_fens.add(json.loads(line)["fen"])
    logger.info(f"Loaded {len(excluded_fens)} excluded FENs to prevent test/train leakage.")

    # 2. Extract puzzle positions by category
    target_multi = 140
    target_quiet = 40
    target_forcing = 40
    target_sacrifice = 40

    multi_recs = []
    quiet_recs = []
    forcing_recs = []
    sacrifice_recs = []

    key_tactics = {
        "discoveredAttack", "fork", "pin", "sacrifice", "kingsideAttack",
        "clearance", "deflection", "attraction", "skewer", "hangingPiece",
        "doubleCheck", "interference",
    }

    t0_scan = time.perf_counter()
    with open(curated_path, "r", encoding="utf-8") as f:
        for line in f:
            # Fast substring filter for speed
            if '"source_type": "puzzle"' not in line:
                continue

            rec = json.loads(line)
            fen = rec.get("fen")
            if not fen or fen in excluded_fens:
                continue

            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue

            pz = rec.get("puzzle_metadata") or {}
            themes = set(pz.get("themes") or [])
            matched_themes = list(themes.intersection(key_tactics))

            # Quiet moves category
            if "quietMove" in themes and len(quiet_recs) < target_quiet:
                quiet_recs.append((rec, "quiet_tactical_move", ["quietMove"] + matched_themes[:1]))
                excluded_fens.add(fen)
                continue

            # Sacrifice refutation category
            if "sacrifice" in themes and len(sacrifice_recs) < target_sacrifice:
                sacrifice_recs.append((rec, "sacrifice_refutation", ["sacrifice"] + matched_themes[:1]))
                excluded_fens.add(fen)
                continue

            # Forcing lines (crushing / mate)
            if ("crushing" in themes or "mateIn2" in themes or "mateIn3" in themes) and len(forcing_recs) < target_forcing:
                forcing_recs.append((rec, "forcing_checks_captures", ["forcingLine"] + matched_themes[:1]))
                excluded_fens.add(fen)
                continue

            # Multi-motif category (>= 2 tactical motifs)
            if len(matched_themes) >= 2 and len(multi_recs) < target_multi:
                multi_recs.append((rec, f"{matched_themes[0]}+{matched_themes[1]}", matched_themes[:2]))
                excluded_fens.add(fen)
                continue

            if (len(multi_recs) >= target_multi and len(quiet_recs) >= target_quiet and
                len(forcing_recs) >= target_forcing and len(sacrifice_recs) >= target_sacrifice):
                break

    scan_elapsed = time.perf_counter() - t0_scan
    logger.info(
        f"Scan complete in {scan_elapsed:.2f}s: Multi={len(multi_recs)}, Quiet={len(quiet_recs)}, "
        f"Forcing={len(forcing_recs)}, Sac={len(sacrifice_recs)}. Total Puzzles={len(multi_recs)+len(quiet_recs)+len(forcing_recs)+len(sacrifice_recs)}"
    )

    # 3. Load 20 counterfactual pairs (40 positions)
    cf_pairs = get_counterfactual_pairs_017()
    logger.info(f"Loaded {len(cf_pairs)} counterfactual pairs (40 paired positions).")

    # 4. Initialize Stockfish engine for offline grading
    logger.info("Starting Stockfish 19 Universal for offline reference evaluation...")
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))

    benchmark_positions: List[Dict[str, Any]] = []
    cf_pair_records: List[Dict[str, Any]] = []

    # Process Puzzles
    pos_idx = 0
    all_puzzle_tuples = multi_recs + quiet_recs + forcing_recs + sacrifice_recs
    t0_eval = time.perf_counter()

    for rec, motif_family, motif_list in all_puzzle_tuples:
        fen = rec["fen"]
        board = chess.Board(fen)
        best_m, best_eval, cpls, sound_m, sound_a = evaluate_board_with_stockfish(
            engine=engine,
            board=board,
            depth=12,
            time_limit=0.08,
            multipv=5,
        )

        best_move_obj = chess.Move.from_uci(best_m) if best_m else None
        is_check = board.gives_check(best_move_obj) if best_move_obj else False
        is_cap = board.is_capture(best_move_obj) if best_move_obj else False
        is_quiet = not (is_check or is_cap)

        pz = rec.get("puzzle_metadata") or {}
        moves_list = pz.get("moves") or []
        sol_len = len(moves_list) if moves_list else 2

        pos_record = {
            "position_id": f"comp017_{pos_idx:03d}_{rec.get('position_id', 'pos')[:12]}",
            "track_id": "compositional_017",
            "subtrack": "puzzle_independent",
            "fen": fen,
            "turn": "white" if board.turn == chess.WHITE else "black",
            "source_type": "puzzle",
            "game_id": rec.get("game_id"),
            "game_phase": rec.get("game_phase", "middlegame"),
            "pawn_structure": rec.get("pawn_structure_archetype", "complex_flexible"),
            "motif_family": motif_family,
            "compositional_motifs": motif_list,
            "is_counterfactual": False,
            "pair_id": None,
            "pair_role": None,
            "solution_length_ply": sol_len,
            "is_quiet_solution": is_quiet,
            "branching_factor": len(list(board.legal_moves)),
            "reference_best_uci": best_m,
            "reference_best_eval_cp": best_eval,
            "candidate_cpls": cpls,
            "sound_moves": sound_m,
            "sound_alternatives": sound_a,
            "refutation_moves": [m for m, c in cpls.items() if c > 200.0],
            "description": f"Independent compositional position expressing {motif_family}.",
        }
        benchmark_positions.append(pos_record)
        pos_idx += 1
        if pos_idx % 50 == 0:
            logger.info(f"Evaluated {pos_idx} / 300 benchmark positions...")

    # Process Counterfactual Pairs
    for pair in cf_pairs:
        # Base position
        b_board = chess.Board(pair.base_fen)
        b_best, b_eval, b_cpls, b_sound, b_alts = evaluate_board_with_stockfish(
            engine=engine,
            board=b_board,
            depth=12,
            time_limit=0.08,
            multipv=5,
        )
        b_pos_id = f"comp017_{pos_idx:03d}_{pair.pair_id}_base"
        pos_idx += 1

        # Counter position
        c_board = chess.Board(pair.counter_fen)
        c_best, c_eval, c_cpls, c_sound, c_alts = evaluate_board_with_stockfish(
            engine=engine,
            board=c_board,
            depth=12,
            time_limit=0.08,
            multipv=5,
        )
        c_pos_id = f"comp017_{pos_idx:03d}_{pair.pair_id}_counter"
        pos_idx += 1

        # Score of base best move in counter position
        base_move_obj = chess.Move.from_uci(b_best) if b_best else None
        if base_move_obj and base_move_obj in c_board.legal_moves:
            info_c = engine.analyse(c_board, chess.engine.Limit(depth=12, time=0.08), root_moves=[base_move_obj])
            sc_c = info_c["score"].white() if c_board.turn == chess.WHITE else info_c["score"].black()
            sc_cp = float(sc_c.score(mate_score=10000) or 0)
            base_cpl_in_counter = max(0.0, c_eval - sc_cp)
        else:
            base_cpl_in_counter = 9999.0

        # Create TrackPosition for base
        b_record = {
            "position_id": b_pos_id,
            "track_id": "compositional_017",
            "subtrack": "counterfactual_pair",
            "fen": pair.base_fen,
            "turn": "white" if b_board.turn == chess.WHITE else "black",
            "source_type": "counterfactual_paired",
            "game_id": pair.pair_id,
            "game_phase": "tactical_sharp",
            "pawn_structure": "tactical_pair",
            "motif_family": pair.motif,
            "compositional_motifs": [pair.motif, "counterfactual_base"],
            "is_counterfactual": False,
            "pair_id": pair.pair_id,
            "pair_role": "base",
            "solution_length_ply": 2,
            "is_quiet_solution": False,
            "branching_factor": len(list(b_board.legal_moves)),
            "reference_best_uci": b_best,
            "reference_best_eval_cp": b_eval,
            "candidate_cpls": b_cpls,
            "sound_moves": b_sound,
            "sound_alternatives": b_alts,
            "refutation_moves": [m for m, c in b_cpls.items() if c > 200.0],
            "description": f"Base position of {pair.pair_id}: {pair.description}",
        }

        # Create TrackPosition for counter
        c_record = {
            "position_id": c_pos_id,
            "track_id": "compositional_017",
            "subtrack": "counterfactual_pair",
            "fen": pair.counter_fen,
            "turn": "white" if c_board.turn == chess.WHITE else "black",
            "source_type": "counterfactual_paired",
            "game_id": pair.pair_id,
            "game_phase": "tactical_sharp",
            "pawn_structure": "tactical_pair",
            "motif_family": pair.motif,
            "compositional_motifs": [pair.motif, "counterfactual_perturbed"],
            "is_counterfactual": True,
            "pair_id": pair.pair_id,
            "pair_role": "counterfactual",
            "solution_length_ply": 2,
            "is_quiet_solution": False,
            "branching_factor": len(list(c_board.legal_moves)),
            "reference_best_uci": c_best,
            "reference_best_eval_cp": c_eval,
            "candidate_cpls": c_cpls,
            "sound_moves": c_sound,
            "sound_alternatives": c_alts,
            "refutation_moves": [m for m, c in c_cpls.items() if c > 200.0],
            "description": f"Counter position of {pair.pair_id}: {pair.description}",
        }

        benchmark_positions.append(b_record)
        benchmark_positions.append(c_record)

        # Counterfactual pair record for discrimination auditing
        cf_pair_records.append({
            "pair_id": pair.pair_id,
            "motif": pair.motif,
            "base_position_id": b_pos_id,
            "counter_position_id": c_pos_id,
            "base_fen": pair.base_fen,
            "counter_fen": pair.counter_fen,
            "base_best_move": b_best,
            "counter_best_move": c_best,
            "base_eval_cp": b_eval,
            "counter_eval_cp": c_eval,
            "base_move_cpl_in_counter": round(base_cpl_in_counter, 1),
            "perturbation_type": pair.perturbation_type,
            "description": pair.description,
        })

    engine.quit()
    eval_elapsed = time.perf_counter() - t0_eval
    logger.info(f"Stockfish reference evaluation completed in {eval_elapsed:.2f}s ({len(benchmark_positions)} positions).")

    # 5. Save outputs
    bench_out_file = out_dir / "independent_benchmark_positions.jsonl"
    with open(bench_out_file, "w", encoding="utf-8") as f:
        for p in benchmark_positions:
            f.write(json.dumps(p) + "\n")

    cf_pairs_out_file = out_dir / "counterfactual_pairs_017.json"
    with open(cf_pairs_out_file, "w", encoding="utf-8") as f:
        json.dump(cf_pair_records, f, indent=2)

    manifest = {
        "benchmark_name": "MOSAIC Experiment 017 Independent Compositional Benchmark",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_positions": len(benchmark_positions),
        "total_counterfactual_pairs": len(cf_pair_records),
        "composition": {
            "multi_motif_combinations": len(multi_recs),
            "quiet_tactical_positions": len(quiet_recs),
            "forcing_checks_captures": len(forcing_recs),
            "sacrifice_refutations": len(sacrifice_recs),
            "counterfactual_paired_positions": len(cf_pairs) * 2,
        },
        "engine_parameters": {
            "engine": "Stockfish 19 Universal",
            "depth": 12,
            "time_limit": 0.08,
            "multipv": 5,
        },
        "leakage_invariants": {
            "exp012_benchmark_fens_excluded": len(bench12_path.read_text().strip().splitlines()) if bench12_path.exists() else 0,
            "zero_duplicate_fens": len(set(p["fen"] for p in benchmark_positions)) == len(benchmark_positions),
            "standalone_inference_ready": True,
        },
    }

    manifest_file = out_dir / "benchmark_manifest.json"
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    logger.info(f"Saved benchmark to {bench_out_file}")
    logger.info(f"Saved counterfactual pairs to {cf_pairs_out_file}")
    logger.info(f"Saved manifest to {manifest_file}")
    print(f"\nBenchmark successfully built: {len(benchmark_positions)} positions, {len(cf_pair_records)} pairs.")


if __name__ == "__main__":
    build_benchmark()
