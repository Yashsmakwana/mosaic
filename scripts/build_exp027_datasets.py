"""MOSAIC Experiment 027 — Full-Corpus Data Inventory, Partitioning & Contrastive Pair Construction Suite.

Builds:
1. experiments/exp027/data_inventory.json
2. experiments/exp027/data_manifest.jsonl
3. experiments/exp027/benchmark_manifest.json
4. experiments/exp027/data/train_pairs.jsonl
5. experiments/exp027/data/val_pairs.jsonl
6. experiments/exp027/pair_manifest.jsonl
"""

import hashlib
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import chess

from mosaic.search.selection_intelligence import fast_see_proxy
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp027.build_datasets")


def canonical_4field(fen: str) -> str:
    """Returns canonical 4-field representation of FEN."""
    return " ".join(fen.strip().split()[:4])


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_inventory_and_datasets():
    setup_logging()
    logger.info("Initializing MOSAIC Experiment 027 Data Inventory & Pair Pipeline...")

    exp027_dir = Path("experiments/exp027")
    data_dir = exp027_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load reserved evaluation FENs to enforce zero leakage
    forbidden_fens: Set[str] = set()
    benchmark_manifest_info = {}

    benchmarks = {
        "dev": Path("experiments/exp025/data/exp025_dev_benchmark.jsonl"),
        "val": Path("experiments/exp025/data/exp025_val_benchmark.jsonl"),
        "sealed_test": Path("experiments/exp025/data/exp025_sealed_test_benchmark.jsonl"),
        "calibrated_historical": Path("experiments/exp025/data/exp025_calibrated_historical_benchmark.jsonl"),
    }

    for b_name, b_path in benchmarks.items():
        assert b_path.exists(), f"Missing benchmark file {b_path}"
        b_hash = sha256_file(b_path)
        count = 0
        with open(b_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
                    r = json.loads(line)
                    fn_c = canonical_4field(r["fen"])
                    # Sealed test and historical are strictly forbidden from training
                    if b_name in ["sealed_test", "calibrated_historical"]:
                        forbidden_fens.add(fn_c)

        benchmark_manifest_info[b_name] = {
            "path": str(b_path).replace("\\", "/"),
            "count": count,
            "sha256": b_hash,
            "reserved_forbidden": b_name in ["sealed_test", "calibrated_historical"],
        }

    logger.info(f"Loaded {len(forbidden_fens)} strictly forbidden evaluation FENs.")

    # 2. Inventory all accessible dataset sources across repository
    raw_sources = [
        {
            "id": "corpus_008_multi_source",
            "path": "data/processed/experiments/008_multi_source_curation/multi_source_curated_positions.jsonl",
            "source_type": "heterogeneous_curated",
            "provenance": "Experiment 008 multi-source integration (human, elite, puzzle, opening)",
            "license": "CC0 / Lichess open database",
            "proposed_use": "training_candidate_pool",
        },
        {
            "id": "corpus_007_human_positions",
            "path": "data/processed/experiments/007_data_curation/experiment_007_curated_positions.jsonl",
            "source_type": "human_game_positions",
            "provenance": "Experiment 007 streaming PGN curation (100k milestone)",
            "license": "CC0 / Lichess open database",
            "proposed_use": "behavioral_priors",
        },
        {
            "id": "tactical_018_train",
            "path": "data/processed/experiments/018_transposition_tactical/tactical_train.jsonl",
            "source_type": "tactical_puzzles",
            "provenance": "Experiment 018 group-disjoint tactical dataset with Stockfish supervision",
            "license": "CC0 / Lichess open database",
            "proposed_use": "tactical_contrastive_train",
        },
        {
            "id": "tactical_018_val",
            "path": "data/processed/experiments/018_transposition_tactical/tactical_val.jsonl",
            "source_type": "tactical_puzzles",
            "provenance": "Experiment 018 group-disjoint tactical validation split",
            "license": "CC0 / Lichess open database",
            "proposed_use": "tactical_contrastive_val",
        },
        {
            "id": "teacher_024_train",
            "path": "experiments/exp024_deep_tactical_value_distillation/data/exp024_teacher_train.jsonl",
            "source_type": "multi_ply_teacher_eval",
            "provenance": "Experiment 024 Stockfish depth-15 root and multi-ply continuation labels",
            "license": "Stockfish GPL-v3 / MOSAIC derived",
            "proposed_use": "tactical_contrastive_train",
        },
        {
            "id": "teacher_024_val",
            "path": "experiments/exp024_deep_tactical_value_distillation/data/exp024_teacher_val.jsonl",
            "source_type": "multi_ply_teacher_eval",
            "provenance": "Experiment 024 Stockfish depth-15 validation split",
            "license": "Stockfish GPL-v3 / MOSAIC derived",
            "proposed_use": "tactical_contrastive_val",
        },
        {
            "id": "exp026_frozen_candidate_pool",
            "path": "experiments/exp026/candidate_pool_manifest.jsonl",
            "source_type": "frozen_candidate_pool",
            "provenance": "Experiment 026 frozen G1 forcing candidate pool (K=5) across 800 benchmark positions",
            "license": "MOSAIC internal",
            "proposed_use": "benchmark_candidate_pool",
        },
    ]

    inventory_records = []
    data_manifest_rows = []

    for src in raw_sources:
        p = Path(src["path"])
        if not p.exists():
            logger.warning(f"Source file missing: {p}")
            continue

        sz_bytes = p.stat().st_size
        sz_mb = round(sz_bytes / (1024 * 1024), 2)
        h_str = sha256_file(p)

        n_rows = 0
        n_overlap = 0
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    n_rows += 1
                    try:
                        r = json.loads(line)
                        if "fen" in r and canonical_4field(r["fen"]) in forbidden_fens:
                            n_overlap += 1
                    except Exception:
                        pass

        status = "eligible"
        exclusion_reason = None
        if src["id"] == "exp026_frozen_candidate_pool":
            status = "reserved_benchmark"
            exclusion_reason = "Frozen evaluation pool used strictly for inference benchmarking"

        rec = {
            "source_id": src["id"],
            "path": src["path"],
            "size_mb": sz_mb,
            "size_bytes": sz_bytes,
            "row_count": n_rows,
            "sha256": h_str,
            "source_type": src["source_type"],
            "provenance": src["provenance"],
            "license": src["license"],
            "proposed_use": src["proposed_use"],
            "status": status,
            "forbidden_benchmark_overlap": n_overlap,
            "exclusion_reason": exclusion_reason,
        }
        inventory_records.append(rec)

        manifest_row = {
            "source_id": src["id"],
            "path": src["path"],
            "sha256": h_str,
            "rows": n_rows,
            "status": status,
        }
        data_manifest_rows.append(manifest_row)

    # Save inventory.json
    inv_path = exp027_dir / "data_inventory.json"
    with open(inv_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": "EXP-MOSAIC-027",
                "timestamp": "2026-10-11T17:15:00+05:30",
                "total_sources_inventoried": len(inventory_records),
                "sources": inventory_records,
            },
            f,
            indent=2,
        )
    logger.info(f"Saved data inventory to {inv_path}")

    # Save data_manifest.jsonl
    man_path = exp027_dir / "data_manifest.jsonl"
    with open(man_path, "w", encoding="utf-8") as f:
        for r in data_manifest_rows:
            f.write(json.dumps(r) + "\n")
    logger.info(f"Saved data manifest to {man_path}")

    # Save benchmark_manifest.json
    bm_path = exp027_dir / "benchmark_manifest.json"
    with open(bm_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_id": "EXP-MOSAIC-027",
                "timestamp": "2026-10-11T17:15:00+05:30",
                "benchmarks": benchmark_manifest_info,
            },
            f,
            indent=2,
        )
    logger.info(f"Saved benchmark manifest to {bm_path}")

    # 3. Construct Verified Tactical Contrastive Pairs (Train & Val)
    # Target: Build pairs (s, m_sound, m_blunder)
    # Primary sources: teacher_024_train (1,760 pos) and tactical_018_train (1,752 pos)
    logger.info("Building tactical contrastive pairs for training and validation...")

    train_sources = [
        Path("experiments/exp024_deep_tactical_value_distillation/data/exp024_teacher_train.jsonl"),
        Path("data/processed/experiments/018_transposition_tactical/tactical_train.jsonl"),
    ]
    val_sources = [
        Path("experiments/exp024_deep_tactical_value_distillation/data/exp024_teacher_val.jsonl"),
        Path("data/processed/experiments/018_transposition_tactical/tactical_val.jsonl"),
    ]

    def extract_pairs(source_files: List[Path], split_name: str) -> List[Dict[str, Any]]:
        pairs: List[Dict[str, Any]] = []
        seen_fens: Set[str] = set()

        for s_path in source_files:
            if not s_path.exists():
                continue
            with open(s_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    fen = r.get("fen", "").strip()
                    if not fen:
                        continue
                    fn_c = canonical_4field(fen)
                    if fn_c in forbidden_fens or fn_c in seen_fens:
                        continue

                    board = chess.Board(fen)
                    if not board.is_valid() or board.is_game_over():
                        continue

                    # Determine sound move
                    sound_m = r.get("target_move_uci")
                    if not sound_m or chess.Move.from_uci(sound_m) not in board.legal_moves:
                        continue

                    # Target value
                    t_val = float(r.get("target_value_deep_scalar", r.get("target_value", 0.9)))

                    # Discover blunder alternatives using SEE
                    legal_moves = [m for m in board.legal_moves if m.uci() != sound_m]
                    if not legal_moves:
                        continue

                    blunder_candidates = []
                    for m in legal_moves:
                        see_cp = fast_see_proxy(board, m)
                        if see_cp <= -100.0:
                            blunder_candidates.append((m.uci(), see_cp))

                    if not blunder_candidates:
                        # Fallback: rank alternatives by SEE and pick worst move if SEE < 0
                        all_see = [(m.uci(), fast_see_proxy(board, m)) for m in legal_moves]
                        all_see.sort(key=lambda x: x[1])
                        if all_see and all_see[0][1] < 0.0:
                            blunder_candidates.append(all_see[0])

                    if blunder_candidates:
                        # Pick the most pronounced tactical blunder
                        blunder_candidates.sort(key=lambda x: x[1])
                        blunder_m, blunder_see = blunder_candidates[0]

                        # Calculate pair confidence based on severity of blunder
                        # Severe piece hang (SEE <= -300) gets confidence 1.0, minor hang gets 0.8
                        confidence = 1.0 if blunder_see <= -300.0 else 0.85

                        pair_rec = {
                            "pair_id": f"{split_name}_{len(pairs):05d}",
                            "position_id": r.get("position_id", f"pos_{len(pairs)}"),
                            "fen": fen,
                            "turn": "white" if board.turn == chess.WHITE else "black",
                            "category": r.get("category", "tactical"),
                            "sound_move_uci": sound_m,
                            "blunder_move_uci": blunder_m,
                            "sound_target_eval": round(t_val, 4),
                            "blunder_see_cp": round(blunder_see, 1),
                            "confidence": confidence,
                            "split": split_name,
                        }
                        pairs.append(pair_rec)
                        seen_fens.add(fn_c)

        return pairs

    train_pairs = extract_pairs(train_sources, "train")
    val_pairs = extract_pairs(val_sources, "val")

    logger.info(f"Constructed {len(train_pairs)} training contrastive pairs (0 leakage).")
    logger.info(f"Constructed {len(val_pairs)} validation contrastive pairs (0 leakage).")

    # Save train_pairs.jsonl
    train_pairs_path = data_dir / "train_pairs.jsonl"
    with open(train_pairs_path, "w", encoding="utf-8") as f:
        for p in train_pairs:
            f.write(json.dumps(p) + "\n")
    logger.info(f"Saved training pairs to {train_pairs_path}")

    # Save val_pairs.jsonl
    val_pairs_path = data_dir / "val_pairs.jsonl"
    with open(val_pairs_path, "w", encoding="utf-8") as f:
        for p in val_pairs:
            f.write(json.dumps(p) + "\n")
    logger.info(f"Saved validation pairs to {val_pairs_path}")

    # Save pair_manifest.jsonl
    pair_manifest_path = exp027_dir / "pair_manifest.jsonl"
    with open(pair_manifest_path, "w", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "split": "train",
                    "path": str(train_pairs_path).replace("\\", "/"),
                    "count": len(train_pairs),
                    "sha256": sha256_file(train_pairs_path),
                }
            )
            + "\n"
        )
        f.write(
            json.dumps(
                {
                    "split": "val",
                    "path": str(val_pairs_path).replace("\\", "/"),
                    "count": len(val_pairs),
                    "sha256": sha256_file(val_pairs_path),
                }
            )
            + "\n"
        )
    logger.info(f"Saved pair manifest to {pair_manifest_path}")

    logger.info("EXP-027 Dataset Construction & Manifest Locking completed successfully!")


if __name__ == "__main__":
    build_inventory_and_datasets()
