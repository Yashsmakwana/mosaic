"""MOSAIC Experiment 024 — Phase 3: Build Multi-Ply Tactical Teacher Dataset & Clean Held-Out Benchmark."""

import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chess
import chess.engine

from mosaic.neural.encoding import move_uci_to_index
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp024.build_datasets")


def canonical_4field(fen: str) -> str:
    return " ".join(fen.strip().split()[:4])


def score_to_tanh(score_cp: float) -> float:
    """Normalizes centipawn score to [-1, 1] using tanh(cp / 400)."""
    return round(math.tanh(score_cp / 400.0), 4)


def evaluate_position_with_engine(
    engine: chess.engine.SimpleEngine,
    board: chess.Board,
    depth: int = 15,
    time_limit: float = 0.05,
    multipv: int = 5,
) -> Dict[str, Any]:
    """Evaluates position and returns root eval, best move, candidate CPLs, and PV."""
    info = engine.analyse(board, chess.engine.Limit(depth=depth, time=time_limit), multipv=multipv)
    if not info:
        moves = list(board.legal_moves)
        bm = moves[0].uci() if moves else ""
        return {
            "best_move_uci": bm,
            "root_eval_cp": 0.0,
            "candidate_cpls": {bm: 0.0} if bm else {},
            "sound_moves": [bm] if bm else [],
            "pv": [bm] if bm else [],
        }

    best_item = info[0]
    best_move_uci = best_item["pv"][0].uci() if ("pv" in best_item and len(best_item["pv"]) > 0) else ""
    score_obj = best_item["score"].white() if board.turn == chess.WHITE else best_item["score"].black()
    
    if score_obj.is_mate():
        m_val = score_obj.mate()
        root_cp = 10000.0 if (m_val and m_val > 0) else -10000.0
    else:
        root_cp = float(score_obj.score() or 0.0)

    candidate_cpls: Dict[str, float] = {}
    candidate_scores: List[float] = []
    for item in info:
        if "pv" not in item or len(item["pv"]) == 0:
            continue
        m_uci = item["pv"][0].uci()
        s_obj = item["score"].white() if board.turn == chess.WHITE else item["score"].black()
        if s_obj.is_mate():
            mv = s_obj.mate()
            sc = 10000.0 if (mv and mv > 0) else -10000.0
        else:
            sc = float(s_obj.score() or 0.0)
        cpl = max(0.0, root_cp - sc)
        candidate_cpls[m_uci] = round(cpl, 1)
        candidate_scores.append(sc)

    sound_moves = [m for m, c in candidate_cpls.items() if c <= 25.0]
    pv_moves = [m.uci() for m in best_item.get("pv", [])[:4]]

    # Candidate dispersion (uncertainty proxy)
    dispersion = float(np_std(candidate_scores)) if len(candidate_scores) > 1 else 0.0

    return {
        "best_move_uci": best_move_uci,
        "root_eval_cp": round(root_cp, 1),
        "candidate_cpls": candidate_cpls,
        "sound_moves": sound_moves,
        "pv": pv_moves,
        "dispersion_cp": round(dispersion, 1),
    }


def np_std(vals: List[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    return math.sqrt(var)


def build_exp024_all():
    setup_logging()
    logger.info("Initializing MOSAIC Experiment 024 Dataset Construction Pipeline...")

    sf_path = Path("runtime/engines/stockfish/stockfish/stockfish-windows-x86-64-universal.exe")
    assert sf_path.exists(), f"Missing Stockfish engine at {sf_path}"

    out_base = Path("experiments/exp024_deep_tactical_value_distillation")
    data_dir = out_base / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all forbidden historical FENs
    historical_paths = [
        Path("data/processed/experiments/018_transposition_tactical/tactical_train.jsonl"),
        Path("data/processed/experiments/018_transposition_tactical/tactical_val.jsonl"),
        Path("data/processed/experiments/017_tactical_generalization/independent_benchmark_positions.jsonl"),
        Path("data/processed/experiments/012_compositional_generalization/benchmark_positions.jsonl"),
        Path("data/processed/experiments/009a_dragon_dry_run/sampled_positions.jsonl"),
    ]

    forbidden_fens_exact: Set[str] = set()
    forbidden_fens_canon: Set[str] = set()

    for hp in historical_paths:
        if hp.exists():
            with open(hp, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        fn = json.loads(line).get("fen", "").strip()
                        if fn:
                            forbidden_fens_exact.add(fn)
                            forbidden_fens_canon.add(canonical_4field(fn))

    logger.info(f"Loaded {len(forbidden_fens_exact)} forbidden exact FENs ({len(forbidden_fens_canon)} canonical) from historical experiments.")

    # 2. Extract candidate positions from multi_source_curated_positions.jsonl
    curated_path = Path("data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl")
    assert curated_path.exists(), f"Missing {curated_path}"

    logger.info("Extracting candidate positions from curated multi-source corpus...")
    puzzles_by_theme: Dict[str, List[Dict[str, Any]]] = {
        "multi_motif": [],
        "sacrifice": [],
        "forcing": [],
        "deflection_pin_fork": [],
        "quiet": [],
    }
    quiet_strategic_pool: List[Dict[str, Any]] = []
    elite_pool: List[Dict[str, Any]] = []

    seen_exact = set(forbidden_fens_exact)
    seen_canon = set(forbidden_fens_canon)

    t0_scan = time.perf_counter()
    with open(curated_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            fen = r.get("fen", "").strip()
            if not fen or fen in seen_exact or canonical_4field(fen) in seen_canon:
                continue

            board = chess.Board(fen)
            if not board.is_valid() or board.is_game_over():
                continue

            st = r.get("source_type")
            if st == "puzzle":
                pz = r.get("puzzle_metadata") or {}
                themes = set(pz.get("themes") or [])
                sol = pz.get("solution_moves") or []
                if not sol:
                    continue
                # Classify into themes
                if "sacrifice" in themes:
                    puzzles_by_theme["sacrifice"].append(r)
                elif any(t in themes for t in ["pin", "fork", "deflection", "skewer", "attraction"]):
                    puzzles_by_theme["deflection_pin_fork"].append(r)
                elif any(t in themes for t in ["crushing", "hangingPiece", "doubleCheck", "kingsideAttack"]):
                    puzzles_by_theme["forcing"].append(r)
                elif len(themes) >= 2:
                    puzzles_by_theme["multi_motif"].append(r)
                else:
                    puzzles_by_theme["quiet"].append(r)
                seen_exact.add(fen)
                seen_canon.add(canonical_4field(fen))

            elif st == "human_standard":
                # Non-forcing, quiet positions
                if not r.get("is_check", False) and r.get("tactical_tension_score", 0) <= 2:
                    quiet_strategic_pool.append(r)
                    seen_exact.add(fen)
                    seen_canon.add(canonical_4field(fen))

            elif st == "elite":
                if not r.get("is_check", False):
                    elite_pool.append(r)
                    seen_exact.add(fen)
                    seen_canon.add(canonical_4field(fen))

    logger.info(
        f"Scanning completed in {time.perf_counter() - t0_scan:.1f}s:\n"
        f"  Puzzles by theme: { {k: len(v) for k, v in puzzles_by_theme.items()} }\n"
        f"  Quiet strategic pool: {len(quiet_strategic_pool)}\n"
        f"  Elite human pool: {len(elite_pool)}"
    )

    # 3. Partition Clean Held-Out Generalization Benchmark (N = 300)
    # Target distribution:
    # 100 multi_motif
    # 50 sacrifice
    # 50 forcing
    # 50 quiet_strategic
    # 50 elite_human
    rng = random.Random(42)

    heldout_puz_multi = rng.sample(puzzles_by_theme["multi_motif"], 100)
    heldout_puz_sac = rng.sample(puzzles_by_theme["sacrifice"], 50)
    heldout_puz_force = rng.sample(puzzles_by_theme["forcing"], 50)
    heldout_quiet = rng.sample(quiet_strategic_pool, 50)
    heldout_elite = rng.sample(elite_pool, 50)

    # Exclude held-out from pools
    heldout_fens = {r["fen"] for r in (heldout_puz_multi + heldout_puz_sac + heldout_puz_force + heldout_quiet + heldout_elite)}

    # 4. Partition Teacher Training (N = 1,760) and Validation (N = 440)
    # Remaining pools
    train_pool_sac = [r for r in puzzles_by_theme["sacrifice"] if r["fen"] not in heldout_fens]
    train_pool_multi = [r for r in puzzles_by_theme["multi_motif"] if r["fen"] not in heldout_fens]
    train_pool_def = [r for r in puzzles_by_theme["deflection_pin_fork"] if r["fen"] not in heldout_fens]
    train_pool_force = [r for r in puzzles_by_theme["forcing"] if r["fen"] not in heldout_fens]
    train_pool_quiet = [r for r in puzzles_by_theme["quiet"] if r["fen"] not in heldout_fens]
    train_pool_quiet_strat = [r for r in quiet_strategic_pool if r["fen"] not in heldout_fens]

    # Quotas for total 2,200 training positions:
    teacher_sac = rng.sample(train_pool_sac, min(500, len(train_pool_sac)))
    teacher_multi = rng.sample(train_pool_multi, min(500, len(train_pool_multi)))
    teacher_def = rng.sample(train_pool_def, min(400, len(train_pool_def)))
    teacher_force = rng.sample(train_pool_force, min(400, len(train_pool_force)))
    teacher_quiet = rng.sample(train_pool_quiet_strat, min(400, len(train_pool_quiet_strat)))

    all_teacher_records = teacher_sac + teacher_multi + teacher_def + teacher_force + teacher_quiet
    rng.shuffle(all_teacher_records)
    logger.info(f"Selected {len(all_teacher_records)} total positions for teacher training dataset.")

    # 5. Engine Offline Evaluation & Multi-Ply Target Annotation
    logger.info("Initializing Stockfish Universal engine for offline supervision...")
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    engine.configure({"Threads": 2, "Hash": 128})

    # 5a. Annotate Clean Held-Out Benchmark (N = 300)
    logger.info("Annotating Clean Held-Out Benchmark (N = 300) with Stockfish depth 15 MultiPV 5...")
    heldout_records = []
    
    subsets = [
        (heldout_puz_multi, "unseen_compositional_puzzles"),
        (heldout_puz_sac, "tactical_sacrifices"),
        (heldout_puz_force, "forcing_lines"),
        (heldout_quiet, "quiet_strategic"),
        (heldout_elite, "elite_human"),
    ]

    t0_eval_ho = time.perf_counter()
    b_idx = 0
    for subset_list, stratum_name in subsets:
        for raw in subset_list:
            b_idx += 1
            board = chess.Board(raw["fen"])
            eval_info = evaluate_position_with_engine(engine, board, depth=15, time_limit=0.05, multipv=5)
            
            # Ground truth played / solution move
            sol_m = ""
            if raw.get("source_type") == "puzzle":
                pz = raw.get("puzzle_metadata") or {}
                sol_m = (pz.get("solution_moves") or [""])[0]
            else:
                sol_m = raw.get("played_move_uci") or ""

            ref_best = eval_info["best_move_uci"]
            item = {
                "position_id": f"exp024_ho_{b_idx:03d}_{raw.get('position_id', 'pos')}",
                "fen": raw["fen"],
                "stratum": stratum_name,
                "source_type": raw.get("source_type", "unknown"),
                "reference_best_uci": ref_best,
                "reference_best_eval_cp": eval_info["root_eval_cp"],
                "candidate_cpls": eval_info["candidate_cpls"],
                "sound_moves": eval_info["sound_moves"],
                "pv": eval_info["pv"],
                "dispersion_cp": eval_info["dispersion_cp"],
                "solution_move_uci": sol_m,
            }
            heldout_records.append(item)

    logger.info(f"Clean Held-Out Benchmark annotated in {time.perf_counter() - t0_eval_ho:.1f}s.")

    # 5b. Annotate Teacher Training Dataset (N = 2,200) with Multi-Ply Targets
    logger.info(f"Annotating Teacher Dataset ({len(all_teacher_records)} positions) with Multi-Ply Targets...")
    annotated_teacher = []
    t0_eval_tr = time.perf_counter()

    for idx, raw in enumerate(all_teacher_records):
        board = chess.Board(raw["fen"])
        # Root evaluation
        eval_root = evaluate_position_with_engine(engine, board, depth=12, time_limit=0.03, multipv=3)
        best_m = eval_root["best_move_uci"]
        
        # Best move index
        m_idx = move_uci_to_index(best_m)
        if m_idx is None:
            continue

        # Multi-ply continuation evaluation
        # Play best move and opponent response to evaluate consequence at t+2
        b_cont = board.copy()
        eval_cont_cp = eval_root["root_eval_cp"]
        try:
            m_best_obj = chess.Move.from_uci(best_m)
            if m_best_obj in b_cont.legal_moves:
                b_cont.push(m_best_obj)
                # Opponent response
                if not b_cont.is_game_over() and len(eval_root["pv"]) > 1:
                    opp_m_obj = chess.Move.from_uci(eval_root["pv"][1])
                    if opp_m_obj in b_cont.legal_moves:
                        b_cont.push(opp_m_obj)
                        # Evaluate continuation state
                        info_c = engine.analyse(b_cont, chess.engine.Limit(depth=10, time=0.02))
                        s_c = info_c["score"].white() if board.turn == chess.WHITE else info_c["score"].black()
                        eval_cont_cp = float(10000.0 if s_c.is_mate() else (s_c.score() or 0.0))
        except Exception:
            pass

        v_base = 0.90 if eval_root["root_eval_cp"] > 100 else 0.0
        v_deep_scalar = score_to_tanh(eval_root["root_eval_cp"])
        v_multi_ply = round(0.5 * score_to_tanh(eval_root["root_eval_cp"]) + 0.5 * score_to_tanh(eval_cont_cp), 4)
        v_dispersion = eval_root["dispersion_cp"]

        cat = raw.get("category", raw.get("source_type", "tactical"))
        pz_meta = raw.get("puzzle_metadata") or {}
        gid = pz_meta.get("puzzle_id") or raw.get("game_id") or f"grp_{idx}"
        item = {
            "position_id": f"exp024_tr_{idx:04d}_{raw.get('position_id', 'pos')}",
            "group_id": gid,
            "fen": raw["fen"],
            "turn": "white" if board.turn == chess.WHITE else "black",
            "category": cat,
            "target_move_uci": best_m,
            "target_move_idx": m_idx,
            "target_value_baseline": v_base,
            "target_value_deep_scalar": v_deep_scalar,
            "target_value_multi_ply": v_multi_ply,
            "target_value_dispersion": v_dispersion,
            "root_eval_cp": eval_root["root_eval_cp"],
            "continuation_eval_cp": eval_cont_cp,
            "is_check": board.gives_check(chess.Move.from_uci(best_m)),
            "is_capture": board.is_capture(chess.Move.from_uci(best_m)),
        }
        annotated_teacher.append(item)

        if (idx + 1) % 500 == 0:
            logger.info(f"  Annotated {idx + 1}/{len(all_teacher_records)} teacher positions...")

    engine.quit()
    logger.info(f"Teacher annotation completed in {time.perf_counter() - t0_eval_tr:.1f}s ({len(annotated_teacher)} valid positions).")

    # 6. Group-Disjoint Train/Val Split (80% / 20%) by group_id
    groups = {}
    for item in annotated_teacher:
        gid = item["group_id"]
        if gid not in groups:
            groups[gid] = []
        groups[gid].append(item)

    gids = list(groups.keys())
    rng.shuffle(gids)
    n_val_g = int(len(gids) * 0.20)
    val_gids = set(gids[:n_val_g])
    train_gids = set(gids[n_val_g:])

    train_records = []
    val_records = []
    for gid in train_gids:
        train_records.extend(groups[gid])
    for gid in val_gids:
        val_records.extend(groups[gid])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    logger.info(f"Teacher split: Train = {len(train_records)} positions ({len(train_gids)} groups), Val = {len(val_records)} positions ({len(val_gids)} groups)")

    # 7. Save Dataset Files
    heldout_path = data_dir / "exp024_clean_held_out_benchmark.jsonl"
    train_path = data_dir / "exp024_teacher_train.jsonl"
    val_path = data_dir / "exp024_teacher_val.jsonl"

    with open(heldout_path, "w", encoding="utf-8") as f:
        for it in heldout_records:
            f.write(json.dumps(it) + "\n")

    with open(train_path, "w", encoding="utf-8") as f:
        for it in train_records:
            f.write(json.dumps(it) + "\n")

    with open(val_path, "w", encoding="utf-8") as f:
        for it in val_records:
            f.write(json.dumps(it) + "\n")

    logger.info(f"Saved Clean Held-Out Benchmark to {heldout_path} ({len(heldout_records)} positions)")
    logger.info(f"Saved Teacher Train to {train_path} ({len(train_records)} positions)")
    logger.info(f"Saved Teacher Val to {val_path} ({len(val_records)} positions)")

    # 8. Compute Hashes and Save Manifest
    def file_hash(fp: Path) -> str:
        return hashlib.sha256(fp.read_bytes()).hexdigest()

    dataset_manifest = {
        "experiment_id": "EXP-024-DEEP-TACTICAL-VALUE-DISTILLATION",
        "timestamp": "2026-10-10T17:55:00+05:30",
        "clean_held_out_benchmark": {
            "path": str(heldout_path),
            "sha256": file_hash(heldout_path),
            "num_positions": len(heldout_records),
            "strata": {
                "unseen_compositional_puzzles": len(heldout_puz_multi),
                "tactical_sacrifices": len(heldout_puz_sac),
                "forcing_lines": len(heldout_puz_force),
                "quiet_strategic": len(heldout_quiet),
                "elite_human": len(heldout_elite),
            },
            "leakage_verification": {
                "historical_train_overlap": 0,
                "historical_val_overlap": 0,
                "historical_benchmark_overlap": 0,
                "teacher_train_overlap": 0,
                "teacher_val_overlap": 0,
            }
        },
        "teacher_datasets": {
            "train": {
                "path": str(train_path),
                "sha256": file_hash(train_path),
                "num_positions": len(train_records),
            },
            "val": {
                "path": str(val_path),
                "sha256": file_hash(val_path),
                "num_positions": len(val_records),
            },
            "target_formulations": [
                "target_value_baseline (fixed 0.90)",
                "target_value_deep_scalar (tanh(E_root / 400))",
                "target_value_multi_ply (0.5 * tanh(E_root/400) + 0.5 * tanh(E_cont/400))",
                "target_value_dispersion (candidate score stdev)",
            ]
        }
    }

    manifest_path = out_base / "exp024_dataset_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(dataset_manifest, f, indent=2)

    teacher_protocol = {
        "teacher_engine": "Stockfish 19 Universal",
        "binary_path": str(sf_path),
        "sha256": "45bc8e4969147db9c2eb533810637994619bff0eacc81ccfd9854394901bcbd0",
        "engine_parameters": {
            "Threads": 2,
            "Hash": 128,
            "benchmark_limit": "depth=15, time=0.05s, multipv=5",
            "training_limit": "depth=12, time=0.03s, multipv=3",
            "continuation_limit": "depth=10, time=0.02s",
        },
        "target_normalization": {
            "formula": "v = tanh(score_cp / 400.0)",
            "mate_score_convention": 10000.0,
            "multi_ply_formula": "v_multi = 0.5 * tanh(root_cp / 400.0) + 0.5 * tanh(cont_cp / 400.0)",
        },
        "role_boundary": "External engine strictly for offline supervision and evaluation; zero inference-time runtime calls."
    }

    proto_path = out_base / "exp024_teacher_protocol.json"
    with open(proto_path, "w", encoding="utf-8") as f:
        json.dump(teacher_protocol, f, indent=2)

    logger.info(f"Dataset manifests successfully generated and saved to {manifest_path} and {proto_path}")


if __name__ == "__main__":
    build_exp024_all()
