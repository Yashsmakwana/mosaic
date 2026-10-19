"""MOSAIC Experiment 028 — Official Release Packaging Suite.

Assembles and certifies the release bundle in releases/mosaic-v1.0.0/:
1. Model weights: releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt (SHA-256 verified)
2. Configuration: releases/mosaic-v1.0.0/config/mosaic_v1_config.json
3. Standalone Engine API: releases/mosaic-v1.0.0/src/mosaic_v1_engine.py
4. Model Card: releases/mosaic-v1.0.0/model/model_card.md
5. User Guide: releases/mosaic-v1.0.0/README.md
6. Checksums Manifest: releases/mosaic-v1.0.0/CHECKSUMS.sha256
7. Release Manifest: experiments/exp028/release_manifest.json
"""

import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def package_release():
    print("Beginning MOSAIC v1.0.0 Release Packaging...")
    release_root = Path("releases/mosaic-v1.0.0")
    model_dir = release_root / "model"
    config_dir = release_root / "config"
    src_dir = release_root / "src"

    for d in [model_dir, config_dir, src_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy and verify candidate weights
    source_ckpt = Path("experiments/exp027/checkpoints/MOSAIC-v1-candidate-exp027.pt")
    target_ckpt = model_dir / "MOSAIC-v1.0.0.pt"

    assert source_ckpt.exists(), f"Missing source checkpoint: {source_ckpt}"
    shutil.copy2(source_ckpt, target_ckpt)

    expected_hash = "77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a"
    actual_hash = sha256_file(target_ckpt)
    assert actual_hash == expected_hash, f"Hash mismatch on copied weights: {actual_hash} != {expected_hash}"
    print(f"Verified release weights: {target_ckpt} (SHA-256: {actual_hash})")

    # 2. Write frozen config JSON
    config_data = {
        "engine_name": "MOSAIC",
        "version": "1.0.0",
        "release_status": "CONDITIONAL GO (Claims Restricted)",
        "model_file": "model/MOSAIC-v1.0.0.pt",
        "model_sha256": actual_hash,
        "model_architecture": {
            "name": "SoftMoEMosaicModel",
            "num_experts": 16,
            "d_model": 128,
            "num_layers": 4,
            "total_parameters": 1939078,
            "moe_type": "soft_gating"
        },
        "selector_configuration": {
            "name": "ConfidenceAwareRanker_S3",
            "S3_ConfidenceAware": {
                "dispersion_threshold": 0.25,
                "margin_threshold": 0.10
            },
            "S2_ImprovedLearned": {
                "w_neural_val": 1.0,
                "w_mat_norm": 0.5,
                "w_policy_prob": 0.5,
                "w_see_safety": 0.5
            },
            "S1_StaticHeuristic": {
                "w_capture": 1.0,
                "w_see": 1.0,
                "w_defense": 100.0,
                "w_check": 50.0,
                "w_center": 20.0
            }
        },
        "candidate_generator": {
            "type": "tactical_forcing_g1",
            "max_candidates_k": 5
        },
        "performance_profile": {
            "mean_latency_ms": 28.5,
            "median_cpl_sealed_test": 165.0,
            "sound_move_rate_pct": 34.67,
            "exact_best_rate_pct": 26.67,
            "mate_blunder_rate_pct": 30.67
        }
    }

    config_path = config_dir / "mosaic_v1_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, indent=2)
    print(f"Saved {config_path}")

    # 3. Write Standalone Engine Python wrapper
    engine_code = '''"""MOSAIC v1.0.0 Standalone Production Engine API.

Usage:
    from releases.mosaic_v1_0_0.src.mosaic_v1_engine import MosaicEngine
    import chess

    engine = MosaicEngine.load_default()
    board = chess.Board()
    result = engine.select_move(board)
    print(f"Selected move: {result['move_uci']} ({result['san']}) in {result['latency_ms']:.1f}ms")
"""

import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import chess
import torch

from mosaic.neural.models import SoftMoEMosaicModel
from mosaic.search.candidate_generator import CandidateGenerator
from mosaic.search.evaluator_leaf import BatchedNeuralLeafEvaluator
from mosaic.search.selection_intelligence import (
    ConfidenceAwareRanker,
    ImprovedLearnedRanker,
    StaticHeuristicRanker,
)


class MosaicEngine:
    """High-level standalone interface for MOSAIC v1.0.0."""

    def __init__(
        self,
        model_path: Path,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ):
        self.device = device or torch.device("cpu")
        self.config = config
        self.model_path = model_path

        # Instantiate neural evaluator
        self.evaluator = BatchedNeuralLeafEvaluator.from_checkpoint(
            model_path, SoftMoEMosaicModel, device=self.device
        )

        # Instantiate modular selectors
        sel_cfg = config["selector_configuration"]
        self.s1 = StaticHeuristicRanker(**sel_cfg["S1_StaticHeuristic"])
        self.s2 = ImprovedLearnedRanker(
            evaluator=self.evaluator, **sel_cfg["S2_ImprovedLearned"]
        )
        self.s3 = ConfidenceAwareRanker(
            learned_ranker=self.s2,
            heuristic_ranker=self.s1,
            **sel_cfg["S3_ConfidenceAware"],
        )

        # Candidate generator
        self.generator = CandidateGenerator(
            evaluator=self.evaluator,
            max_candidates=config.get("candidate_generator", {}).get("max_candidates_k", 5),
            expand_tactical=True,
        )

    @classmethod
    def load_default(cls, base_dir: Optional[Path] = None) -> "MosaicEngine":
        """Loads engine from standard release layout."""
        if base_dir is None:
            base_dir = Path(__file__).resolve().parent.parent

        cfg_file = base_dir / "config" / "mosaic_v1_config.json"
        with open(cfg_file, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        model_file = base_dir / cfg["model_file"]
        return cls(model_path=model_file, config=cfg)

    def select_move(
        self,
        board: chess.Board,
        candidate_moves: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Selects the best move for current board position.

        Args:
            board: chess.Board instance
            candidate_moves: Optional pre-filtered UCI move strings. If None,
                CandidateGenerator dynamically proposes top-K moves.

        Returns:
            Dictionary containing selected_move, san, latency_ms, scores.
        """
        if board.is_game_over():
            return {
                "move_uci": None,
                "san": None,
                "is_game_over": True,
                "latency_ms": 0.0,
            }

        t0 = time.perf_counter()

        # 1. Candidate Generation
        if candidate_moves is None:
            cands = self.generator.generate(board)
            cand_ucis = [m.uci() for m in cands]
        else:
            cand_ucis = candidate_moves

        if not cand_ucis:
            legal = list(board.legal_moves)
            best_uci = legal[0].uci() if legal else None
            return {
                "move_uci": best_uci,
                "san": board.san(chess.Move.from_uci(best_uci)) if best_uci else None,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }

        # 2. Confidence-Aware Selection
        res = self.s3.select(board, cand_ucis)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "move_uci": res.selected_move_uci,
            "san": res.selected_move_san,
            "latency_ms": round(lat_ms, 2),
            "score": res.selected_score,
            "uncertainty": res.uncertainty_score,
            "candidates_evaluated": cand_ucis,
            "candidate_scores": res.candidate_scores,
        }
'''

    engine_api_path = src_dir / "mosaic_v1_engine.py"
    with open(engine_api_path, "w", encoding="utf-8") as f:
        f.write(engine_code)
    print(f"Saved {engine_api_path}")

    # 4. Write model_card.md
    model_card = f"""# MOSAIC v1.0.0 Model Card

## Model Details
- **Model Name:** MOSAIC v1.0.0
- **Version:** 1.0.0
- **Architecture:** Soft Mixture of Experts (SoftMoE) with 16 Experts, Soft-Gating Routing, and Linear Value/Policy Heads
- **Parameters:** 1,939,078 (~1.94M)
- **Model File:** `model/MOSAIC-v1.0.0.pt`
- **File Size:** 7,788,901 bytes (7.43 MB)
- **SHA-256 Checksum:** `{actual_hash}`
- **Training Pipeline:** Multi-Objective Contrastive Learning (T3: Smooth L1 Value Regression + Confidence-Weighted Contrastive Margin + Policy Cross-Entropy)
- **License:** Open Research / MIT Compatible (Built from CC0 Lichess puzzles & public games)

---

## Intended Use
- **Primary Domain:** Responsive, stylized chess play for human interaction on CPU hardware.
- **Hardware Targets:** Standard laptop/desktop CPU (single thread, 28 ms mean latency) and future edge devices (ESP32-S3).
- **Out of Scope:** High-stakes tournament play, engine rating maximization, or automated puzzle grading without deep search.

---

## Verified Benchmark Performance

| Benchmark | Total Positions | Sound Moves ($\le 25$ cp) | Median CPL | Mate Blunder Rate | Exact Best Move | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Sealed Test** | 300 | 34.67% (104/300) | 165.0 cp | 30.67% (92/300) | 26.67% (80/300) | 28.5 ms |
| **Calibrated Historical** | 300 | 36.33% (109/300) | 485.5 cp | 30.00% (90/300) | 33.33% (100/300) | 28.4 ms |

---

## Critical Safety & Tactical Limitations
- **0-Ply Horizon Blindness:** In sharp tactical positions, additive material and SEE weights can cause the agent to prefer capturing a minor piece over preventing a forced mate. Mate-blunder rate is 30.67%.
- **Candidate Pool Constraint:** In 16.7% of positions, the candidate generator fails to propose any sound move.
"""
    model_card_path = model_dir / "model_card.md"
    with open(model_card_path, "w", encoding="utf-8") as f:
        f.write(model_card)
    print(f"Saved {model_card_path}")

    # 5. Write README.md
    readme_content = f"""# MOSAIC v1.0.0 — Multi-Perspective Chess Intelligence

MOSAIC v1.0.0 is an ultra-lightweight, 1.94M-parameter SoftMoE chess intelligence designed for human-interactive play and low-resource environments.

## Quickstart

```python
import chess
from releases.mosaic_v1_0_0.src.mosaic_v1_engine import MosaicEngine

# 1. Initialize engine
engine = MosaicEngine.load_default()

# 2. Select move from position
board = chess.Board()
result = engine.select_move(board)

print(f"Move: {{result['move_uci']}} ({{result['san']}}) in {{result['latency_ms']}} ms")
```

## Key Properties
- **Inference Latency:** 28.5 ms mean on laptop CPU.
- **Model Footprint:** 7.4 MB on disk, ~71 MB net RAM.
- **Median Loss:** 165.0 centipawns on sealed benchmark.
- **Legal Guarantee:** 100% legal moves.

## Status & Disclaimers
This release is certified under **CONDITIONAL GO (Claims Restricted)**. It is an expressive style-conditioned candidate ranker, not a tactical engine. See `model/model_card.md` for known limitations.
"""
    readme_path = release_root / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content)
    print(f"Saved {readme_path}")

    # 6. Generate CHECKSUMS.sha256
    release_files = [
        target_ckpt,
        config_path,
        engine_api_path,
        model_card_path,
        readme_path,
    ]

    checksums_path = release_root / "CHECKSUMS.sha256"
    checksum_lines = []
    manifest_assets = []

    for f_path in release_files:
        rel_p = f_path.relative_to(release_root).as_posix()
        f_hash = sha256_file(f_path)
        sz = f_path.stat().st_size
        checksum_lines.append(f"{f_hash}  {rel_p}")
        manifest_assets.append({
            "relative_path": rel_p,
            "sha256": f_hash,
            "size_bytes": sz,
        })

    with open(checksums_path, "w", encoding="utf-8") as f:
        f.write("\n".join(checksum_lines) + "\n")
    print(f"Saved {checksums_path}")

    # 7. Write experiments/exp028/release_manifest.json
    rel_manifest = {
        "release_tag": "v1.0.0",
        "release_id": "MOSAIC-v1.0.0",
        "timestamp": "2026-10-11T18:46:00+05:30",
        "verdict": "CONDITIONAL GO — CANDIDATE VALID, RELEASE CLAIMS RESTRICTED",
        "release_root": str(release_root).replace("\\", "/"),
        "assets": manifest_assets,
        "certified_gates": {
            "Gate_A_Checkpoint_Integrity": "PASS",
            "Gate_B_Results_Reproducibility": "PASS",
            "Gate_C_Anti_Leakage": "PASS",
            "Gate_D_Statistical_Superiority": "FAIL (Restricted Claim)",
            "Gate_E_Latency_SLA": "PASS",
            "Gate_F_Resource_Footprint": "PASS",
            "Gate_G_Functional_Robustness": "PASS",
            "Gate_H_Tactical_Safety": "FAIL (Restricted Claim: 30.7% Mate Blunders)",
            "Gate_I_Lineage_Transparency": "PASS",
            "Gate_J_Packaging": "PASS"
        }
    }

    manifest_json_path = Path("experiments/exp028/release_manifest.json")
    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump(rel_manifest, f, indent=2)
    print(f"Saved {manifest_json_path}")
    print("Release packaging completed successfully!")


if __name__ == "__main__":
    package_release()
