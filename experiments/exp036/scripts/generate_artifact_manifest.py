"""MOSAIC EXP-036: Checkpoint & Artifact Manifest Generator.

Computes exact SHA-256 hashes for all 17 preregistered deliverables and artifacts.
Saves: experiments/exp036/checkpoint_and_artifact_manifest.json (Deliverable 15).
"""

import hashlib
import json
from pathlib import Path
import sys
import time

FILES_TO_MANIFEST = [
    # Certified Model Checkpoint
    "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
    # Core Engine & Tests
    "experiments/exp036/mosaic_volatility_gating_engine.py",
    "tests/prime/test_exp036_volatility_gating.py",
    # Audits & Specifications
    "experiments/exp036/exp035_discrepancy_and_reproducibility_audit.md",
    "experiments/exp036/EXP036_EXPERIMENT_SPEC.md",
    "experiments/exp036/mathematical_and_implementation_spec.md",
    "experiments/exp036/nmp_lmr_gating_specification.md",
    "experiments/exp036/closed_structure_failure_analysis.md",
    "experiments/exp036/sacrifice_verification_regression_suite.md",
    "experiments/exp036/dataset_manifest_and_leakage_audit.md",
    # Certified Datasets
    "experiments/exp036/datasets/benchmark_80.jsonl",
    "experiments/exp036/datasets/expanded_sacrifice_suite.jsonl",
    "experiments/exp036/datasets/closed_structure_suite.jsonl",
    # Arm Definitions
    "experiments/exp036/arm_definitions_and_hashes.json",
    # Result Artifacts
    "experiments/exp036/results/position_level_results.jsonl",
    "experiments/exp036/results/ablation_results.csv",
    "experiments/exp036/results/match_play_results.json",
    "experiments/exp036/results/match_play_pgns.pgn",
    "experiments/exp036/results/match_play_report.md",
    "experiments/exp036/results/statistical_report.json",
    "experiments/exp036/results/runtime_profiling.json",
    "experiments/exp036/results/runtime_report.md",
    "experiments/exp036/results/adversarial_failure_catalogue.json",
    "experiments/exp036/results/adversarial_failure_report.md",
    "experiments/exp036/final_research_report.md",
]


def generate_manifest(output_path: str = "experiments/exp036/checkpoint_and_artifact_manifest.json") -> None:
    manifest = {
        "experiment_id": "EXP-MOSAIC-036",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "certified_checkpoint": {
            "path": "releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt",
            "expected_sha256": "77f534ce016aae7214abe256bcbd77d6d35252c7ffbc6e34c7ecc3dfc8dee96a",
            "observed_sha256": "",
            "verified": False,
        },
        "artifacts": {},
    }

    ckpt_path = Path("releases/mosaic-v1.0.0/model/MOSAIC-v1.0.0.pt")
    if ckpt_path.exists():
        sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        manifest["certified_checkpoint"]["observed_sha256"] = sha
        manifest["certified_checkpoint"]["verified"] = (sha == manifest["certified_checkpoint"]["expected_sha256"])

    for rel_path in FILES_TO_MANIFEST:
        p = Path(rel_path)
        if p.exists():
            data = p.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            manifest["artifacts"][rel_path] = {
                "sha256": sha,
                "bytes": len(data),
                "status": "EXISTS",
            }
        else:
            manifest["artifacts"][rel_path] = {
                "sha256": None,
                "bytes": 0,
                "status": "PENDING",
            }

    out_p = Path(output_path)
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated artifact manifest at {output_path} ({len(manifest['artifacts'])} items).")


if __name__ == "__main__":
    generate_manifest()
