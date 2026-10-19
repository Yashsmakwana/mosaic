"""MOSAIC Experiment 026 — Candidate Pool Freezing & Benchmark Manifest Builder.

Freezes the candidate pool using EXP-025 G1 Forcing Generator at K = 5 across:
1. Dev Benchmark (N = 100)
2. Val Benchmark (N = 100)
3. Sealed Test Benchmark (N = 300)
4. Calibrated Historical Benchmark (N = 300)

Produces:
- experiments/exp026/candidate_pool_manifest.jsonl
- experiments/exp026/benchmark_manifest.json
"""

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List

import chess
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator, GeneratorMode
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.utils.logging import get_logger, setup_logging

logger = get_logger("exp026.freeze_pool")


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def freeze_candidate_pools():
    setup_logging()
    logger.info("Starting candidate pool freezing for Experiment 026...")

    exp026_dir = Path("experiments/exp026")
    exp026_dir.mkdir(parents=True, exist_ok=True)
    (exp026_dir / "data").mkdir(parents=True, exist_ok=True)

    # Base paths
    exp025_data_dir = Path("experiments/exp025/data")
    ckpt_path = Path("data/processed/experiments/018_transposition_tactical/checkpoints/moe_tactical_value_only.pt")
    assert ckpt_path.exists(), f"Missing model checkpoint {ckpt_path}"

    benchmarks = {
        "dev": exp025_data_dir / "exp025_dev_benchmark.jsonl",
        "val": exp025_data_dir / "exp025_val_benchmark.jsonl",
        "sealed_test": exp025_data_dir / "exp025_sealed_test_benchmark.jsonl",
        "calibrated_historical": exp025_data_dir / "exp025_calibrated_historical_benchmark.jsonl",
    }

    # Load neural evaluator
    device = torch.device("cpu")
    logger.info("Loading baseline SoftMoE model...")
    evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(ckpt_path, SoftMoEMosaicModel, device=device)

    # Frozen G1 generator at K=5
    gen = CandidateGenerator(mode=GeneratorMode.G1, candidate_budget=5, beam_width=3)
    gen_config = {"mode": "G1", "budget": 5, "beam_width": 3}

    # Load cache for CPLs
    cache_path = exp025_data_dir / "stockfish_grade_cache.json"
    cache: Dict[str, Dict[str, float]] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)

    manifest_records: List[Dict[str, Any]] = []
    bench_stats: Dict[str, Dict[str, Any]] = {}

    for bench_name, bench_path in benchmarks.items():
        assert bench_path.exists(), f"Missing benchmark partition {bench_path}"
        logger.info(f"Processing benchmark: {bench_name} ({bench_path})...")

        positions = []
        with open(bench_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    positions.append(json.loads(line))

        n_pos = len(positions)
        sound_covered_count = 0
        exact_covered_count = 0
        zero_sound_count = 0
        total_candidates = 0

        for idx, pos in enumerate(positions):
            pid = pos.get("position_id", f"{bench_name}_{idx}")
            fen = pos["fen"]
            board = chess.Board(fen)
            legal_moves = list(board.legal_moves)
            ref_best = pos.get("reference_best_uci", "")
            ref_eval = float(pos.get("reference_best_eval_cp", 0.0))
            cand_cpls = {k: float(v) for k, v in pos.get("candidate_cpls", {}).items()}
            stratum = pos.get("stratum", "unknown")

            # Evaluate neural policy
            eval_res = evaluator.evaluate(board)
            policy_moves = eval_res.top_moves

            # Generate candidate moves using frozen G1 at K=5
            props = gen.generate_detailed(board, policy_moves)
            cand_ucis = [p.move.uci() for p in props]

            # Verify 100% legality
            is_all_legal = all(chess.Move.from_uci(m) in board.legal_moves for m in cand_ucis)
            assert is_all_legal, f"Illegal move found in candidates for {pid}!"

            total_candidates += len(cand_ucis)
            exact_in_set = (ref_best in cand_ucis)
            if exact_in_set:
                exact_covered_count += 1

            # Check sound coverage
            fen_key = " ".join(fen.split()[:4])
            has_sound = False
            graded_cpls: Dict[str, float] = {}

            for m in cand_ucis:
                if m == ref_best:
                    cpl = 0.0
                elif m in cand_cpls:
                    cpl = cand_cpls[m]
                elif fen_key in cache and m in cache[fen_key]:
                    cpl = cache[fen_key][m]
                else:
                    cpl = 10000.0  # fallback

                graded_cpls[m] = cpl
                if cpl <= 25.0:
                    has_sound = True

            if has_sound:
                sound_covered_count += 1
            else:
                zero_sound_count += 1

            rec = {
                "position_id": pid,
                "benchmark": bench_name,
                "fen": fen,
                "turn": "w" if board.turn == chess.WHITE else "b",
                "stratum": stratum,
                "legal_moves_count": len(legal_moves),
                "candidate_moves": cand_ucis,
                "num_candidates": len(cand_ucis),
                "generator_config": gen_config,
                "is_all_legal": is_all_legal,
                "reference_best_uci": ref_best,
                "reference_best_eval_cp": ref_eval,
                "candidate_cpls": graded_cpls,
                "has_sound_candidate": has_sound,
                "has_exact_best": exact_in_set,
            }
            manifest_records.append(rec)

        bench_stats[bench_name] = {
            "num_positions": n_pos,
            "sound_covered_count": sound_covered_count,
            "sound_covered_pct": round(sound_covered_count / n_pos * 100.0, 2),
            "exact_covered_count": exact_covered_count,
            "exact_covered_pct": round(exact_covered_count / n_pos * 100.0, 2),
            "zero_sound_count": zero_sound_count,
            "zero_sound_pct": round(zero_sound_count / n_pos * 100.0, 2),
            "mean_candidates": round(total_candidates / n_pos, 2),
        }
        logger.info(
            f"[{bench_name}] Frozen G1 (K=5) -> Sound: {bench_stats[bench_name]['sound_covered_pct']}%, "
            f"Exact: {bench_stats[bench_name]['exact_covered_pct']}%, "
            f"ZeroSound: {bench_stats[bench_name]['zero_sound_pct']}%, "
            f"MeanCands: {bench_stats[bench_name]['mean_candidates']}"
        )

    # Save candidate pool manifest
    pool_path = exp026_dir / "candidate_pool_manifest.jsonl"
    logger.info(f"Saving candidate pool manifest to {pool_path}...")
    with open(pool_path, "w", encoding="utf-8") as f:
        for r in manifest_records:
            f.write(json.dumps(r) + "\n")

    pool_sha256 = compute_sha256(pool_path)
    logger.info(f"Candidate pool manifest SHA-256: {pool_sha256}")

    # Build benchmark manifest
    bench_manifest = {
        "experiment_id": "EXP-MOSAIC-026",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "generator_frozen": {
            "generator": "G1_Tactical_Forcing_Expansion",
            "budget_k": 5,
            "beam_width": 3,
            "source_implementation": "src/mosaic/search/candidate_generator.py",
        },
        "candidate_pool_manifest": {
            "path": str(pool_path),
            "sha256": pool_sha256,
            "total_records": len(manifest_records),
        },
        "benchmarks": {
            b_name: {
                "source_path": str(b_path),
                "sha256": compute_sha256(b_path),
                "stats": bench_stats[b_name],
            }
            for b_name, b_path in benchmarks.items()
        },
        "model_baseline": {
            "checkpoint_path": str(ckpt_path),
            "sha256": compute_sha256(ckpt_path),
        },
    }

    manifest_json_path = exp026_dir / "benchmark_manifest.json"
    logger.info(f"Saving benchmark manifest to {manifest_json_path}...")
    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump(bench_manifest, f, indent=2)

    logger.info("EXP-026 Candidate pool freezing completed successfully!")


if __name__ == "__main__":
    freeze_candidate_pools()
